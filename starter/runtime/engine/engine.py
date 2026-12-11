"""Per-rank engine: load -> ingest prefix state -> warm up kernels -> capture one round graph ->
one host launch, then the device relaunches the graph each round until the token budget is reached."""
from __future__ import annotations

import json
import os
import time

import torch
import torch.distributed as dist

from .state import SLOT0

CKPT = os.environ.get("NMB_CKPT", "/local_models/DeepSeek-V4.1-Flash-1017")


def log(rank, *a):
    print(f"[rank{rank} {time.strftime('%H:%M:%S')}]", *a, flush=True)


def pool_keys(S):
    """(dump key, static pool) pairs: the post-prefill state, named as in the SGLang reference dump."""
    keys = [(f"target.kv.swa_kv_pool.kv_buffer[{l}]", S.swa[l]) for l in range(len(S.swa))]
    keys.append(("target.kv.kv_pools{1}.kv_buffer[0]", S.c1))
    keys.append(("target.kv.index_pools{1}.index_k_with_scale_buffer[0]", S.idx[20]))
    for k, l in enumerate((2, 8, 14)):
        keys.append((f"target.kv.kv_pools{{2}}.kv_buffer[{k}]", S.c2[l]))
        keys.append((f"target.kv.index_pools{{2}}.index_k_with_scale_buffer[{k}]", S.idx[l]))
        keys.append((f"target.kv.compress_state_pools[{l}].kv_score_buffer.kv_score", S.c2_state[l]))
    keys += [(f"draft.kv.swa_kv_pool.kv_buffer[{s}]", S.dswa[s]) for s in range(len(S.dswa))]
    return keys


def export_state(S):
    """Nonzero rows of every state pool (same format as the reference dump: rows + raw bytes)."""
    out = {}
    for key, t in pool_keys(S):
        tv = t.view(torch.uint8) if t.dtype != torch.uint8 else t
        flat = tv.reshape(tv.shape[0], -1)
        rows = (flat != 0).any(dim=1).nonzero().flatten()
        out[key] = dict(rows=rows.cpu(), data=t[rows].view(torch.uint8).cpu())
    out["target.engram_history"] = dict(full=S.engram_hist.cpu())
    out["batch.seq_lens"] = S.L.cpu()
    return out


def _remap_swa(dst, e, src_slots, dst_slots, page=256, tok_bytes=576, scale_bytes=8):
    """Copy token entries of a dumped V4 SWA pool (page layout [page x 576 B payload | page x 8 B scales | pad])
    from SGLang's SWA slots to this runtime's slots (= full slots)."""
    rows = e["rows"].to(dst.device).long()
    data = e["data"].to(dst.device).view(len(rows), -1)
    where = torch.full((int(rows.max()) + 1,), -1, dtype=torch.int64, device=dst.device)
    where[rows] = torch.arange(len(rows), device=dst.device)
    sp, so = src_slots // page, src_slots % page
    keep = (sp < where.numel())
    sp, so, ds = sp[keep], so[keep], dst_slots[keep]
    ri = where[sp]
    keep = ri >= 0
    ri, so, ds = ri[keep], so[keep], ds[keep]
    dp, do = ds // page, ds % page
    b = torch.arange(tok_bytes, device=dst.device)
    dst[dp.unsqueeze(1), (do * tok_bytes).unsqueeze(1) + b] = data[ri.unsqueeze(1), (so * tok_bytes).unsqueeze(1) + b]
    b = torch.arange(scale_bytes, device=dst.device)
    off = page * tok_bytes
    dst[dp.unsqueeze(1), off + (do * scale_bytes).unsqueeze(1) + b] = \
        data[ri.unsqueeze(1), off + (so * scale_bytes).unsqueeze(1) + b]


def ingest_prefix(S, path, rank):
    """Copy the post-prefill state (prompt KV / compressor / indexer / draft-window / engram history)
    dumped from the SGLang reference into the static pools.  Full slots are identical by construction
    (slot = 256 + position); SGLang's SWA pool recycles its slots once the prompt outgrows it (>16K tokens),
    so SWA entries are moved through its full -> SWA mapping (shared by the target and draft SWA pools)."""
    d = torch.load(path, weights_only=False)
    L = int(d["batch.seq_lens"][0])
    f2s = None
    m = d.get("target.kv.full_to_swa_index_mapping")
    if m is not None and "rows" in m:
        full = torch.arange(SLOT0, SLOT0 + L, dtype=torch.int64, device=S.dev)
        table = torch.zeros(int(m["rows"].max()) + 1, dtype=torch.int64, device=S.dev)
        table[m["rows"].to(S.dev)] = m["data"].to(S.dev).view(torch.int64)
        src = table[full.clamp(max=table.numel() - 1)]
        mapped = (full < table.numel()) & (src > 0)
        if not bool((src[mapped] == full[mapped]).all()):
            f2s = (src[mapped], full[mapped])
    for key, dst in pool_keys(S):
        e = d[key]
        if f2s is not None and "swa_kv_pool" in key:
            _remap_swa(dst, e, *f2s)
            continue
        rows = e["rows"].to(dst.device)
        data = e["data"].to(dst.device).view(dst.dtype).view(len(rows), *dst.shape[1:])
        assert int(rows.max()) < dst.shape[0], (key, int(rows.max()), dst.shape)
        dst[rows] = data
    S.engram_hist.copy_(d["target.engram_history"]["full"].to(S.dev))
    return L


def weights_digest(W) -> dict:
    """name -> [dtype, shape, byte sum, position-weighted byte sum] of every tensor reachable from the loaded weights
    (T1.1: prepare_weights may only add re-laid-out copies; the loaded weights themselves are never modified in place).
    The weighted sum (byte x (offset mod 65521 + 1), chunk-weighted) also changes when bytes are only moved, e.g. an
    in-place re-layout.  One pass over each tensor on its own device, a few seconds for the 128 GiB of one rank."""
    out, seen = {}, set()
    step = 1 << 26  # chunks: the int64 temporaries are 8 B per byte
    weights = {}

    def walk(obj, name, depth):
        if depth > 8 or id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, torch.Tensor):
            t = obj.detach()
            if t.numel() == 0:
                out[name] = [str(t.dtype), list(t.shape), 0]
                return
            b = t.contiguous().view(-1).view(torch.uint8) if t.dtype != torch.bool else t.contiguous().view(torch.uint8)
            w = weights.get(b.device)
            if w is None:
                w = weights[b.device] = torch.arange(step, device=b.device, dtype=torch.int64) % 65521 + 1
            plain, weighted = 0, 0
            for c, i in enumerate(range(0, b.numel(), step)):
                x = b[i:i + step].to(torch.int64)
                plain += int(x.sum())
                weighted += (c + 1) * int((x * w[:x.numel()]).sum())
            out[name] = [str(t.dtype), list(t.shape), plain, weighted]
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{name}.{k}", depth + 1)
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                walk(v, f"{name}[{i}]", depth + 1)
        elif getattr(obj, "__dict__", None) is not None and not isinstance(obj, type) \
                and type(obj).__module__.split(".")[0] not in ("torch", "builtins"):
            for k, v in vars(obj).items():
                walk(v, f"{name}.{k}", depth + 1)

    walk(W, "W", 0)  # every sum is read back with int(): no separate synchronisation needed
    return out


class Engine:
    def __init__(self, rank, world, args):
        from . import kern_rt as kern, round as rnd, state, tail, weights
        from .engram_tables import build_engram_tables
        self.rank, self.world, self.args = rank, world, args
        self.rnd, self.tail = rnd, tail
        torch.cuda.set_device(rank)
        t0 = time.time()
        self.W = weights.load_weights_cached(CKPT, rank, world, n_layers=args.n_layers, log=lambda m: (
            log(rank, m) if rank == 0 and ("loaded in" in m or "cached in" in m or m.endswith("0 loaded")) else None))
        log(rank, f"weights {time.time() - t0:.0f}s")
        self.C = kern.Comms(rank, world, dist.group.WORLD)
        self.autotune_cache = kern.load_autotune_cache(rank)
        log(rank, "flashinfer autotune cache:", self.autotune_cache or "none found")
        self.S = state.State(max_ctx=args.max_ctx, max_rounds=args.max_rounds, n_layers=len(self.W.layers))
        free, total = torch.cuda.mem_get_info()
        log(rank, f"static state {self.S.bytes() / 2**30:.2f} GiB at max_ctx {args.max_ctx}; "
                  f"device free {free / 2**30:.1f} / {total / 2**30:.1f} GiB after weights + state")
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(CKPT, trust_remote_code=True)
        self.eh = build_engram_tables(json.load(open(os.path.join(CKPT, "config.json")))["text_config"], tok,
                                      self.S.dev)
        self.c = rnd.Ctx(self.S, self.W, self.C, rank, world, self.eh)
        self.c.trace = rnd.Tracer(self.S, args.trace_level)
        self.prefiller = None
        self.check_freqs()
        self.w_digest_loaded = weights_digest(self.W)  # T1.1: the loaded weights must stay unchanged from here on
        self.prepare_block_code()

    def prepare_block_code(self, blocks=None):
        """Run the block code's one-time hooks before any capture: prepare_weights (lossless weight re-layout,
        registered in S.prep) and declare_workspace (static workspace in S.ws).  Both are optional."""
        if blocks is None:
            from . import blocks
        for hook in ("prepare_weights", "declare_workspace"):
            fn = getattr(blocks, hook, None)
            if fn is not None:
                fn(self.c)
        torch.cuda.synchronize()

    def check_freqs(self):
        """RoPE tables must be bit-identical to the reference model's (built on GPU there)."""
        p = os.path.join(os.path.dirname(self.args.prefix_state), f"weights_rank{min(self.rank, 1)}.pt")
        if self.rank not in (0, 1) or not os.path.exists(p):
            return
        d = torch.load(p, weights_only=False, mmap=True)
        for key, r in (("target:model.layers.2.self_attn.freqs_cis", 1), ("draft:stages.0.self_attn.freqs_cis", 0)):
            ref = d[key]["data"]
            ok = torch.equal(torch.view_as_real(self.S.freqs[r]).cpu(), torch.view_as_real(ref))
            log(self.rank, f"freqs table ratio{r} bit-identical to reference: {ok}")

    # ------------------------------------------------------------------ state
    def reset(self, first_token: int = None, prompt_ids=None):
        """Start a request.  prompt_ids given: own prefill (engine.prefill) writes the post-prefill state and
        returns the first token; otherwise the reference dump is ingested (exact-decode comparison interface)."""
        S = self.S
        from .state import R_V
        n_prompt = len(prompt_ids) if prompt_ids is not None else None
        if n_prompt is not None:  # every position the request can write must fit the static pools
            assert n_prompt + self.args.budget + 2 * R_V <= S.max_ctx, \
                f"prompt {n_prompt} + budget {self.args.budget} + 2 verify blocks exceeds max_ctx {S.max_ctx}"
        if prompt_ids is not None:
            if self.prefiller is None:
                from .prefill import Prefill
                self.prefiller = Prefill(self.c)
            first_token = self.prefiller.run(list(prompt_ids))
            L = len(prompt_ids)
        else:
            for t in S.swa + S.dswa + [S.c1] + list(S.c2.values()) + list(S.idx.values()) + list(S.c2_state.values()):
                t.zero_()
            L = ingest_prefix(S, self.args.prefix_state.format(rank=self.rank), self.rank)
            assert L + self.args.budget + 2 * R_V <= S.max_ctx, \
                f"ingested length {L} + budget {self.args.budget} + 2 verify blocks exceeds max_ctx {S.max_ctx}"
        self.first_token = first_token
        S.L.fill_(L)
        S.bonus.fill_(first_token)
        S.ki_commit.zero_()
        S.ctrl.zero_()
        S.ctrl[1] = self.args.max_rounds
        S.ctrl[5] = self.args.budget
        S.ctrl[6] = 1  # the prefill token
        S.out_tokens.zero_()
        S.out_commit.zero_()
        S.stamps.zero_()
        S.reset_workspace()
        self.tail.kt_prepare(self.c)
        torch.cuda.synchronize()
        dist.barrier()
        return first_token

    # ------------------------------------------------------------------ run modes
    def run_eager(self, n_rounds):
        for _ in range(n_rounds):
            self.rnd.run_round(self.c, None, relaunch=False)
            torch.cuda.synchronize()
            if int(self.S.ctrl[2]):
                break

    def release_activations(self):
        """Drop references to the last round's / prefill's activations (persistent engine: memory per job)."""
        c = self.c
        for k in ("h", "prev_pre", "pre_attn", "logits", "target_tok", "o_partial", "h_draft", "pre_draft", "img_mask",
                  "tf_draft", "tf_draft_frozen"):
            if hasattr(c, k):
                setattr(c, k, None)
        c.engram_kv, c.aux = {}, []
        if self.prefiller is not None:
            self.prefiller.published = None
            self.prefiller.last_logits = None

    def teacher_forced(self, ref_tokens, start):
        """Decode with the verify rows filled with the reference continuation (all rows committed each round):
        returns full-vocabulary logits [n_rounds, R_V, VOCAB] (row k of round j predicts ref_tokens[j*R_V + k + 1])
        on this rank.  Eager; the production graph never sees the forcing."""
        from .state import R_V
        start()
        S, c = self.S, self.c
        S.bonus.fill_(ref_tokens[0])
        n = len(ref_tokens)
        pad = lambda j: ref_tokens[j] if j < n else ref_tokens[-1]
        out, self.tf_accept = [], []
        for j in range(0, n - 1, R_V):
            c.force_verify = torch.tensor([pad(j + k) for k in range(R_V)], dtype=torch.int64, device=S.dev)
            c.force_bonus = torch.tensor([pad(j + R_V)], dtype=torch.int64, device=S.dev)
            self.rnd.run_round(c, None, relaunch=False)
            out.append(c.logits.float().clone())
            # draft acceptance on the reference text: leading draft tokens equal to the target's argmax there (taken
            # here from the logits T1.3 judges, not from a token the block code reports)
            t = out[-1].view(R_V, -1)[: R_V - 1].argmax(-1)
            self.tf_accept.append(int(torch.cumprod((c.tf_draft_frozen == t).to(torch.int32), 0).sum()))
        torch.cuda.synchronize()
        c.force_verify = c.force_bonus = None
        return torch.stack(out)

    def capture(self):
        from . import rt
        s = torch.cuda.Stream()
        torch.cuda.synchronize()
        dist.barrier()
        self.graph = rt.capture_round(lambda rec: self.rnd.run_round(self.c, rec, relaunch=True), s)
        self.stream = s
        return self.graph

    def run_graph(self, profile=False):
        """One host launch; the device relaunches the round graph until KT sets stop.  With profile=True the
        host side of the loop window is recorded (CUDA runtime/driver API calls + GPU activity)."""
        torch.cuda.synchronize()
        dist.barrier()
        mem0 = (torch.cuda.memory_allocated(), torch.cuda.mem_get_info()[0], torch.cuda.memory_reserved())
        prof = None
        if profile:
            from torch.profiler import ProfilerActivity, profile as tprofile
            prof = tprofile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
            prof.__enter__()
        t0 = time.time()
        with torch.cuda.stream(self.stream):
            torch.cuda.nvtx.range_push("loop")
            self.graph.launch()
            self.stream.synchronize()
            torch.cuda.nvtx.range_pop()
        dt = time.time() - t0

        api = []
        if prof is not None:
            prof.__exit__(None, None, None)
            for e in prof.events():
                if e.device_type.name == "CPU" and e.name.startswith(("cuda", "cu")) :
                    api.append(e.name)
            gpu = [e for e in prof.events() if e.device_type.name == "CUDA"]
            api_summary = {n: api.count(n) for n in sorted(set(api))}
        else:
            gpu, api_summary = [], {}
        torch.cuda.synchronize()
        mem1 = (torch.cuda.memory_allocated(), torch.cuda.mem_get_info()[0], torch.cuda.memory_reserved())
        return dict(wall_s=dt, mem_before=mem0, mem_after=mem1, host_cuda_api_in_loop=api_summary,
                    gpu_kernels_seen_by_profiler=len(gpu))

    def results(self):
        S = self.S
        ctrl = S.ctrl.cpu().tolist()
        n = min(ctrl[0], S.max_rounds)
        commits = S.out_commit[:n].cpu().tolist()
        toks = S.out_tokens[:n].cpu().tolist()
        out = [self.first_token]
        for c_, t in zip(commits, toks):
            out += t[:c_]
        return dict(rounds=n, ctrl=ctrl, commit_lens=commits, correct=S.out_correct[:n].cpu().tolist(),
                    output_ids=out[:self.args.budget], out_tokens=toks, stamps_ns=S.stamps[:n].cpu().tolist())

    def trace_dump(self, path):
        torch.save({k: v.cpu() for k, v in self.c.trace.bufs.items()}, path)
