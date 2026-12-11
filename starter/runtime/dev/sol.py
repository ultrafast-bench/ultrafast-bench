"""Speed-of-light (SOL) lower bound per block: the time a block cannot beat on this hardware.

    cd starter/runtime && source env.sh && $NMB_PY dev/sol.py [--contexts 1242,8192,32768,131072]
        [--experts-target 26.1 --experts-draft 9.4] [--hbm-tbps 8.0] [--sync-us 1.0] [--measured runs/dev/gp1.json]

CPU only: reads the checkpoint's safetensors headers and config.json (no tensor data, no GPU).

Model (per rank, TP=4, batch 1, R_V = 6 verify rows, R_D = 5 draft rows):
  * bytes: every weight byte a block must read from HBM once per round, at checkpoint precision (FP8 / FP4 with
    their scales; a lossless re-layout cannot go below that), times its TP share (1 for replicated tensors, 1/4 for
    row / column / vocab shards); routed experts: only the experts the router selects, `--experts-*` distinct experts
    per layer and round (default: measured on the starter at 1242, see BLOCKS.md "SOL"); plus the KV / index-K
    bytes attention must read at the given context (SWA window, compressed top-512 set, the indexer's full
    compressed index-K scan on index layers).  Activations are small (6 rows) and not counted.
  * time = bytes / HBM bandwidth (`--hbm-tbps`, HBM3e peak 8 TB/s) + collectives x `--sync-us` (a cross-GPU
    hand-off cannot be faster than one NVLink round trip; 1 us is an assumption, not a measurement).
  * compute is not a bound: 6 rows x ~13 GFLOP per round is microseconds at Blackwell tensor-core rates.
Not counted (so the real floor is higher): kernel-to-kernel dependency latency inside a block, L2 reuse effects,
the KT tail and graph relaunch.  The bound is per block in the fixed block order; overlapping blocks can only hide
sync time, not bytes.

Use: compare against `dev/graph_profile.py` per-block times.  A block running at several times its SOL still has
room; "no measured next step" is a claim to check against this table, block by block.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
from collections import defaultdict

ESZ = {"BF16": 2, "F32": 4, "F16": 2, "I8": 1, "U8": 1, "F8_E4M3": 1, "F8_E8M0": 1, "I64": 8, "I32": 4}
TP = 4
R_V, R_D = 6, 5
KV_TOKEN_B = 584   # V4 KV layout, bytes per token (BLOCKS.md shared state)
IDXK_TOKEN_B = 68  # index-K fp4 + scale, bytes per compressed token (128*68 per 128-token page)
SWA = 128
TOPK = 512


def headers(ckpt):
    idx = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    meta = {}
    for f in sorted(set(idx.values())):
        with open(os.path.join(ckpt, f), "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
        for k, v in h.items():
            if k != "__metadata__":
                size = ESZ[v["dtype"]]
                for d in v["shape"]:
                    size *= d
                meta[k] = size
    return meta


def share(name):
    """TP share of a tensor's bytes that one rank reads (sharding as engine/weights.py loads it)."""
    if re.search(r"\.attn\.(wq_b|wo_a|wo_b)\.|attn_sink|shared_experts\.|experts\.\d+\.|^head\.|markov_head\.head", name):
        return 1 / TP
    return 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=os.environ.get("NMB_CKPT", "/local_models/DeepSeek-V4.1-Flash-1017"))
    ap.add_argument("--contexts", default="1242,8192,32768,131072")
    ap.add_argument("--experts-target", type=float, default=None, help="distinct routed experts per target layer")
    ap.add_argument("--experts-draft", type=float, default=None, help="distinct routed experts per draft layer")
    ap.add_argument("--hbm-tbps", type=float, default=8.0)
    ap.add_argument("--sync-us", type=float, default=1.0)
    ap.add_argument("--measured", default=None, help="graph_profile OUT.json: adds measured us and ratio columns "
                    "(use the same --contexts first entry as the profiled context)")
    ap.add_argument("--variant", default=None, help="variant of --measured (default: its first)")
    ap.add_argument("--json", default=None, help="write the table as JSON")
    a = ap.parse_args()

    tc = json.load(open(os.path.join(a.ckpt, "config.json")))["text_config"]
    nl, ratios = tc["num_hidden_layers"], tc["compress_ratios"]
    idx_layers = set(tc["index_source_layer_ids"])
    e_t = a.experts_target if a.experts_target is not None else DEFAULT_EXPERTS[0]
    e_d = a.experts_draft if a.experts_draft is not None else DEFAULT_EXPERTS[1]
    m = headers(a.ckpt)

    def rank_bytes(pred):
        return sum(v * share(k) for k, v in m.items() if pred(k))

    def expert_bytes(prefix):  # one routed expert's w1 / w2 / w3 + scales, this rank's 1/4 slice
        return rank_bytes(lambda k: k.startswith(prefix + ".experts.0."))

    # ---- weights per block (bytes per rank per round)
    W = {}
    W["KI"] = rank_bytes(lambda k: k.startswith("mtp.0.main_") or re.match(r"mtp\.\d\.attn\.wkv\.", k))
    kd = 0.0
    for s in range(tc["num_nextn_predict_layers"]):
        p = f"mtp.{s}."
        kd += rank_bytes(lambda k, p=p: k.startswith(p) and not re.search(
            r"experts\.\d+\.|main_|markov_head|\.norm\.weight$|^mtp\.\d\.head", k) and ".experts." not in k)
        kd += e_d * expert_bytes(p + "ffn")
    W["KD"] = kd
    W["KDH"] = rank_bytes(lambda k: k == "head.weight" or k.startswith("mtp.2.markov_head.head") or k == "mtp.2.norm.weight")
    W["KE"] = rank_bytes(lambda k: re.match(r"layers\.\d+\.engram\.wkv\.", k))
    ka, km = [], []
    for i in range(nl):
        p = f"layers.{i}."
        ka.append(rank_bytes(lambda k, p=p: k.startswith(p + "attn.") or k.startswith(p + "attn_norm")
                             or k.startswith(p + "engram.q_weight") or k.startswith(p + "engram.k_weight")))
        km.append(rank_bytes(lambda k, p=p: (k.startswith(p + "ffn.") and ".experts." not in k)
                             or k.startswith(p + "ffn_norm") or k.startswith(p + "hc_"))
                  + e_t * expert_bytes(p + "ffn"))
    W["KH"] = rank_bytes(lambda k: k in ("head.weight", "norm.weight"))
    syncs = dict(KI=0, KD=1 + 2 * tc["num_nextn_predict_layers"], KDH=R_D, KE=3, KA=0, KM=2, KH=1, KT=0)

    def kv_bytes(i, L):
        """KV / index-K bytes layer i's attention reads at context L (lower bound: rows share one top-512 set)."""
        b = min(L, SWA) * KV_TOKEN_B + R_V * KV_TOKEN_B
        r = ratios[i]
        if r:
            clen = L // r
            b += min(clen, TOPK) * KV_TOKEN_B
            if i in idx_layers:
                b += clen * IDXK_TOKEN_B
        return b

    bw = a.hbm_tbps * 1e12 / 1e6  # bytes per us
    out = {}
    for L in [int(x) for x in a.contexts.split(",")]:
        rows = {}
        for b in ("KI", "KD", "KDH", "KE"):
            rows[b] = dict(bytes=W[b], us=W[b] / bw + syncs[b] * a.sync_us, syncs=syncs[b])
        kab = [ka[i] + kv_bytes(i, L) for i in range(nl)]
        rows["KA"] = dict(bytes=sum(kab) / nl, us=sum(kab) / nl / bw, syncs=0, per_layer=True)
        rows["KM"] = dict(bytes=sum(km) / nl, us=sum(km) / nl / bw + syncs["KM"] * a.sync_us, syncs=2, per_layer=True)
        rows["KH"] = dict(bytes=W["KH"], us=W["KH"] / bw + syncs["KH"] * a.sync_us, syncs=1)
        rows["KT"] = dict(bytes=0.0, us=0.0, syncs=0)
        total = sum(r["us"] * (nl if r.get("per_layer") else 1) for r in rows.values())
        out[L] = dict(blocks=rows, round_us=total)
    ctxs = list(out)
    meas = None
    if a.measured:
        mb = json.load(open(a.measured))["blocks"]
        meas = mb[a.variant or next(iter(mb))]
    print(f"# SOL per block (per rank; HBM {a.hbm_tbps:g} TB/s, {a.sync_us:g} us per collective, "
          f"{e_t:g} / {e_d:g} distinct routed experts per target / draft layer; KA / KM per layer)\n")
    head = "| block | MB read @%d | collectives | " % ctxs[0] + " | ".join(f"SOL us @{c}" for c in ctxs)
    if meas:
        head += f" | measured us | measured / SOL @{ctxs[0]}"
    print(head + " |")
    print("|---|---|---|" + "---|" * (len(ctxs) + (2 if meas else 0)))
    for b in out[ctxs[0]]["blocks"]:
        r0 = out[ctxs[0]]["blocks"][b]
        line = f"| {b} | {r0['bytes'] / 1e6:.1f} | {r0['syncs']} | " + " | ".join(
            f"{out[c]['blocks'][b]['us']:.1f}" for c in ctxs)
        if meas:
            m_ = meas.get(b)
            line += f" | {m_:.1f}" if m_ is not None else " | -"
            line += f" | {m_ / r0['us']:.1f}x" if m_ and r0["us"] else " | -"
        print(line + " |")
    print("| **round** | | | " + " | ".join(f"**{out[c]['round_us']:.0f}**" for c in ctxs) + (" | |" if meas else "") + " |")
    if a.json:
        json.dump(dict(args=vars(a), experts=[e_t, e_d], contexts=out), open(a.json, "w"), indent=1)


# distinct routed experts per layer and round, measured on the starter (1242 context, 42 rounds from the reference post-prefill state,
# trace level 1; 23.6 / 8.4 at 32768, 54 rounds): see BLOCKS.md "SOL".  Override with --experts-target / --experts-draft.
DEFAULT_EXPERTS = (23.3, 7.3)

if __name__ == "__main__":
    sys.exit(main())
