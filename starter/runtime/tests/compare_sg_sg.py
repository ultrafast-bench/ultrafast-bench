"""SGLang-vs-SGLang run-to-run spread (threshold baseline for tests/compare_lp.py):

  free-running  first differing output token between two SGLang graph-mode runs of the same prompt and the top-N
                membership of each run's token in the other's distribution there;
  shared prefix per-position KL / top-1 agreement at the positions before that first difference (both runs
                conditioned on the same prefix; SGLang has no teacher-forced mode, so this is the comparable spread);
  accept        tokens per round of each run.

usage: compare_sg_sg.py <runA_trace_rank{rank}.pt> <runA.json> <runB_trace_rank{rank}.pt> <runB.json> [out.json]"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_lp import TOP_N, ref_position_logits  # noqa: E402


def main():
    a_ids = json.load(open(sys.argv[2]))["output_ids"]
    b_ids = json.load(open(sys.argv[4]))["output_ids"]
    pa, acc_a = ref_position_logits(sys.argv[1], len(a_ids))
    pb, acc_b = ref_position_logits(sys.argv[3], len(b_ids))
    n = min(len(a_ids), len(b_ids))
    first = next((j for j in range(n) if a_ids[j] != b_ids[j]), None)
    rep = dict(n=n, first_diff=first, first_token_equal=a_ids[0] == b_ids[0])
    if first is not None and first in pa and first in pb:
        la, lb = torch.log_softmax(pa[first], -1), torch.log_softmax(pb[first], -1)
        rep.update(a_in_b_topN=a_ids[first] in lb.topk(TOP_N).indices.tolist(),
                   b_in_a_topN=b_ids[first] in la.topk(TOP_N).indices.tolist(),
                   margin_a=float(la[a_ids[first]] - la[b_ids[first]]),
                   margin_b=float(lb[b_ids[first]] - lb[a_ids[first]]),
                   a_gap_to_b_topN=max(0.0, float(lb.topk(TOP_N).values[-1] - lb[a_ids[first]])),
                   b_gap_to_a_topN=max(0.0, float(la.topk(TOP_N).values[-1] - la[b_ids[first]])))
    kls, top1 = [], []
    for j in range(1, first if first is not None else n):
        if j in pa and j in pb:
            la, lb = torch.log_softmax(pa[j], -1), torch.log_softmax(pb[j], -1)
            kls.append(float((la.exp() * (la - lb)).sum()))
            top1.append(int(la.argmax()) == int(lb.argmax()))
    rep["shared_prefix"] = dict(n=len(kls), kl_mean=sum(kls) / max(1, len(kls)), kl_max=max(kls) if kls else None,
                                top1_agree=sum(top1) / max(1, len(top1)))

    def tpr(ids, acc):
        tot, k = 1, 0
        for k, cl in enumerate(acc):
            tot += cl
            if tot >= len(ids):
                break
        return (len(ids) - 1) / (k + 1)

    rep["accept"] = dict(a_tokens_per_round=tpr(a_ids, acc_a), b_tokens_per_round=tpr(b_ids, acc_b))
    print(json.dumps(rep, indent=1))
    if len(sys.argv) > 5:
        json.dump(dict(rep, kl=kls), open(sys.argv[5], "w"), indent=1)


if __name__ == "__main__":
    main()
