"""End-to-end correctness against the SGLang graph-mode reference without token-level equality:

  free-running  greedy output of both sides; at the first differing position each side's token must be in the
                other side's top-N logprobs there (vLLM check_logprobs_close; near_tie_tol optional), comparison
                stops after it.
  teacher-forced  per-position KL(ref || ours) and top-1 agreement on the reference token sequence (our verify
                rows filled with the reference tokens, every row committed).
  accept        tokens per round of the free-running decode vs the reference.

Distributions: ours from the traced graph run (logits#0, every verify row) and the teacher-forced run; the
reference's from its four rank traces (lm_head shards, rank-major vocab), using only the verify rows conditioned
on the true prefix (row < that round's commit).

usage: compare_lp.py <engine_result.json> <engine_graph_trace_rank0.pt> <tf_logits.pt> <ref_trace_rank{r}.pt>
                     <ref_run.json> [out.json]"""
from __future__ import annotations

import json
import sys

import torch

TOP_N = 5
CONFIDENT = 1.0  # nats: reference top-1 margin above which the argmax is not a near-tie


def wilson(k, n, z=1.96):
    """95% Wilson interval of a proportion k / n."""
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (round(c - h, 4), round(c + h, 4))


def tf_stats(ref_pos, lg, n_tok):
    """KL(ref || lg) and top-1 agreement at every position with a reference distribution; also restricted to
    positions whose reference top-1 margin exceeds CONFIDENT."""
    kls, agree, conf, margins, gaps = [], [], [], [], []
    valid = True
    R_V = lg.shape[1]
    for rnd in range(lg.shape[0]):
        for k in range(R_V):
            j = rnd * R_V + k + 1
            if j >= n_tok or j not in ref_pos:
                continue
            if not torch.isfinite(ref_pos[j]).all() or not torch.isfinite(lg[rnd, k]).all():
                valid = False
                continue
            p_ref = torch.log_softmax(ref_pos[j].float(), -1)
            p_our = torch.log_softmax(lg[rnd, k].float(), -1)
            kls.append(max(0.0, float((p_ref.exp() * (p_ref - p_our)).sum())))
            a = int(p_ref.argmax()) == int(p_our.argmax())
            agree.append(a)
            t2 = p_ref.topk(2).values
            margins.append(float(t2[0] - t2[1]))
            if float(t2[0] - t2[1]) > CONFIDENT:
                conf.append(a)
            # boundary gap (check_logprobs_close): how far each side's argmax lies below the other's top-N
            ta, tb = int(p_ref.argmax()), int(p_our.argmax())
            g = max(0.0, float(p_our.topk(TOP_N).values[-1] - p_our[ta]), float(p_ref.topk(TOP_N).values[-1] - p_ref[tb]))
            gaps.append(g)
    n = len(kls)
    srt = sorted(kls)
    return dict(n=n, valid=valid and n == n_tok - 1, kl_mean=sum(kls) / max(1, n), kl_p90=srt[int(0.9 * (n - 1))] if n else None,
                kl_p99=srt[int(0.99 * (n - 1))] if n else None, per_position_margin=margins, per_position_gap=gaps,
                max_boundary_gap=max(gaps) if gaps else 0.0,
                kl_max=srt[-1] if n else None, top1_agree=sum(agree) / max(1, n), top1_ci95=wilson(sum(agree), n),
                n_confident=len(conf), top1_agree_confident=sum(conf) / max(1, len(conf)),
                top1_confident_ci95=wilson(sum(conf), len(conf)), per_position_kl=kls, per_position_agree=agree,
                per_position_confident_agree=conf)


def ref_position_logits(ref_trace_pattern, n_tokens):
    """{output index j >= 1: full-vocab logits} from the reference's verify replays."""
    shards, accepts = [], None
    for r in range(4):
        t = torch.load(ref_trace_pattern.format(rank=r), weights_only=False, mmap=True, map_location="cpu")
        if accepts is None:
            accepts = [int(d["accept_lens"][0]) for d in t["decode"] if d["kind"] == "decode"]
        # verify replays = the ones that recorded the LM head (draft replays record none; with NMB_DUMP_ONLY they
        # record nothing at all, so the replay list does not alternate draft / verify)
        shards.append([[x for name, x in vr if name == "lm_head.out.1"][0].float()
                       for vr in t["replays"] if any(name == "lm_head.out.1" for name, _ in vr)])
    pos, j = {}, 1
    for rnd, cl in enumerate(accepts):
        if rnd >= len(shards[0]):
            break
        full = torch.cat([shards[r][rnd] for r in range(4)], dim=-1)  # [R_V, VOCAB]
        for k in range(cl):
            if j + k < n_tokens:
                pos[j + k] = full[k]
        j += cl
        if j >= n_tokens:
            break
    return pos, accepts


def own_position_logits(trace, commits, n_tokens):
    lg = trace["logits#0"]
    pos, j = {}, 1
    for rnd, cl in enumerate(commits):
        for k in range(cl):
            if j + k < n_tokens:
                pos[j + k] = lg[rnd][k].float()
        j += cl
    return pos


def main():
    res = json.load(open(sys.argv[1]))
    r0 = res[0] if isinstance(res, list) else res
    eng = r0.get("graph_traced", r0["graph"])  # tokens / commits of the run whose logits were traced
    ours_trace = torch.load(sys.argv[2], weights_only=False, mmap=True, map_location="cpu")
    tf = torch.load(sys.argv[3], weights_only=False, map_location="cpu")
    refrun = json.load(open(sys.argv[5]))
    ref_ids, our_ids = refrun["output_ids"], eng["output_ids"]
    n = min(len(ref_ids), len(our_ids))
    ref_pos, ref_acc = ref_position_logits(sys.argv[4], len(ref_ids))
    our_pos = own_position_logits(ours_trace, eng["commit_lens"], len(our_ids))
    rep = dict(n_tokens=n, complete=len(our_ids) >= len(ref_ids), first_token_equal=ref_ids[0] == our_ids[0])
    # ---------------- free-running (check_logprobs_close)
    fr = dict(passed=True, first_diff=None)
    if any(j not in our_pos or not bool(torch.isfinite(our_pos[j]).all()) for j in range(1, n)):
        fr.update(passed=False, evaluable=False, why="missing or nonfinite free-running logits")
    for j in range(n):
        if not fr.get("evaluable", True):
            break
        if ref_ids[j] == our_ids[j]:
            continue
        fr["first_diff"] = j
        if j == 0:  # first token: our prefill logits (SGLang's prefill logits are not in its dump: one-sided)
            import os
            pl = sys.argv[1] + ".prefill_logits.pt"
            if not os.path.exists(pl):
                fr.update(passed=False, evaluable=False, why="first token differs and no prefill logits recorded")
                break
            lo = torch.log_softmax(torch.load(pl, weights_only=False, map_location="cpu")["logits"].float().view(-1), -1)
            if not bool(torch.isfinite(lo).all()):
                fr.update(passed=False, evaluable=False, why="nonfinite prefill logits")
                break
            to = lo.topk(TOP_N)
            ref_in_ours = ref_ids[0] in to.indices.tolist()
            fr.update(evaluable=True, one_sided=True, ours_tok=our_ids[0], ref_tok=ref_ids[0], ref_in_ours_topN=ref_in_ours,
                      ours_in_ref_topN=None, ours_margin=float(lo[our_ids[0]] - lo[ref_ids[0]]),
                      ours_top=[(int(i), round(float(v), 4)) for v, i in zip(to.values, to.indices)],
                      ours_gap_to_ref_topN=0.0, ref_gap_to_ours_topN=0.0 if ref_in_ours else float(to.values[-1] - lo[ref_ids[0]]))
            fr["passed"] = ref_in_ours
            break
        if j not in ref_pos or j not in our_pos:
            fr.update(passed=False, evaluable=False, why="no logits at the first differing position")
            break
        lr, lo = torch.log_softmax(ref_pos[j], -1), torch.log_softmax(our_pos[j], -1)
        tr, to = lr.topk(TOP_N), lo.topk(TOP_N)
        ours_in_ref = our_ids[j] in tr.indices.tolist()
        ref_in_ours = ref_ids[j] in to.indices.tolist()
        fr.update(ours_tok=our_ids[j], ref_tok=ref_ids[j], ours_in_ref_topN=ours_in_ref, ref_in_ours_topN=ref_in_ours,
                  ref_top=[(int(i), round(float(v), 4)) for v, i in zip(tr.values, tr.indices)],
                  ours_top=[(int(i), round(float(v), 4)) for v, i in zip(to.values, to.indices)],
                  ref_margin=float(lr[ref_ids[j]] - lr[our_ids[j]]), ours_margin=float(lo[our_ids[j]] - lo[ref_ids[j]]))
        # near_tie_tol (vLLM check_logprobs_close): a token missing from the other side's top-N passes if its
        # logprob there is within tol of that side's N-th logprob; the gap is reported, the gate applies tol
        fr["ours_gap_to_ref_topN"] = 0.0 if ours_in_ref else float(tr.values[-1] - lr[our_ids[j]])
        fr["ref_gap_to_ours_topN"] = 0.0 if ref_in_ours else float(to.values[-1] - lo[ref_ids[j]])
        fr["passed"] = ours_in_ref and ref_in_ours
        break
    rep["free_running"] = fr
    # ---------------- teacher-forced KL / top-1 on the reference sequence (+ our own run-to-run spread)
    lg, toks = tf["logits"], tf["ref_tokens"]
    if toks != ref_ids:
        raise ValueError("teacher-forced reference sequence changed")
    rep["teacher_forced"] = tf_stats(ref_pos, lg, len(toks))
    if "logits_b" in tf:  # baseline: two teacher-forced runs of this decode (SGLang's native top-k order)
        lb = tf["logits_b"]
        own_pos = {rnd * lb.shape[1] + k + 1: lb[rnd, k] for rnd in range(lb.shape[0]) for k in range(lb.shape[1])}
        rep["teacher_forced_run_to_run"] = tf_stats(own_pos, lg, len(toks))
    # ---------------- teacher-forced draft acceptance (gate) on the reference text
    if "accept" in tf:
        rep["tf_accept"] = dict(per_round=tf["accept"], per_round_b=tf.get("accept_b"),
                                mean=sum(tf["accept"]) / max(1, len(tf["accept"])),
                                mean_b=sum(tf["accept_b"]) / max(1, len(tf["accept_b"])) if tf.get("accept_b") else None)
    # ---------------- free-running accept (reported only: it measures which text each run diverged into)
    ours_rounds = eng["rounds"]
    ref_rounds = None
    acc = 1
    for k, cl in enumerate(ref_acc):
        acc += cl
        if acc >= len(ref_ids):
            ref_rounds = k + 1
            break
    rep["accept"] = dict(ours_tokens_per_round=(len(our_ids) - 1) / max(1, ours_rounds),
                         ref_tokens_per_round=(len(ref_ids) - 1) / max(1, ref_rounds or len(ref_acc)),
                         ours_commits=eng["commit_lens"], ref_commits=ref_acc[:ref_rounds])
    out = json.dumps(rep, indent=1)
    print(out)
    if len(sys.argv) > 6:
        json.dump(rep, open(sys.argv[6], "w"), indent=1)


if __name__ == "__main__":
    main()
