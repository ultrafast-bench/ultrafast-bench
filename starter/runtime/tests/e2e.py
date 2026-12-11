"""T1.3 end-to-end distribution rule (rubric v3; TESTS.md).  Teacher-forced on the SGLang reference text from the frozen-
prefill snapshot; the repeats of a context are pooled (about 900 positions; the 10-token job has 31).
  KL mean, KL p99 (over every pooled position)  <=  factor_kl x starter value (long contexts); the 10-token job,
      which has no baseline of its own (the starter equals the reference there), uses the widest long-context value
  draft acceptance per round (pooled rounds)    >=  factor_accept x starter value   (contexts in accept_gated)
Token-level statistics (top-1, confident top-1, free-running first divergence) are reported, not judged: KL covers what
they catch, and they add near-tie noise (rubric v3 section 2.2).  A context that fails may be run once more
(repeats 3-5); it passes if either set passes.

  python tests/e2e.py failing OUT_PREFIX     -> the contexts whose first set fails (for run_suite.sh's retest)"""
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {"10": "short", "1242": "1242_L300", "8192": "8192_L300", "32768": "32768_L300"}
SETS = {"10": (["r0"], ["r1"]), "1242": (["r0", "r1", "r2"], ["r3", "r4", "r5"]),
        "8192": (["r0", "r1", "r2"], ["r3", "r4", "r5"]), "32768": (["r0", "r1", "r2"], ["r3", "r4", "r5"])}


def baseline():
    return json.load(open(os.path.join(HERE, "e2e_baseline.json")))


def judge_set(prefix, ctx, reps, base=None):
    """One set of repeats of one context.  Missing / short / non-finite evidence fails."""
    b = base or baseline()
    kl, acc, why = [], [], []
    for r in reps:
        p = f"{prefix}.{NAMES[ctx]}.snap.{r}.lp.json"
        try:
            d = json.load(open(p))
        except (OSError, ValueError):
            return dict(passed=False, why=f"missing {os.path.basename(p)}")
        tf = d.get("teacher_forced") or {}
        k = tf.get("per_position_kl") or []
        if len(k) < b["min_positions"][ctx] // len(SETS[ctx][0]) or not tf.get("valid", False):
            why.append(f"{r}: {len(k)} valid positions")
        kl += k
        acc += (d.get("tf_accept") or {}).get("per_round") or []
    if why or not kl or not all(math.isfinite(x) for x in kl):
        return dict(passed=False, why="; ".join(why) or "no / non-finite KL")
    s = sorted(kl)
    stat = dict(n=len(kl), kl_mean=sum(kl) / len(kl), kl_p99=s[int(0.99 * (len(s) - 1))],
                accept=sum(acc) / len(acc) if acc else None, rounds=len(acc))
    st = b["starter"][ctx]
    floor = {k: max(b["starter"][c][k] for c in b["floor_contexts"]) for k in ("kl_mean", "kl_p99")}
    lim = dict(kl_mean=b["factor_kl"] * max(st["kl_mean"], floor["kl_mean"]) if ctx not in b["floor_contexts"]
               else b["factor_kl"] * st["kl_mean"],
               kl_p99=b["factor_kl"] * max(st["kl_p99"], floor["kl_p99"]) if ctx not in b["floor_contexts"]
               else b["factor_kl"] * st["kl_p99"])
    fails = [k for k in ("kl_mean", "kl_p99") if stat[k] > lim[k]]
    if ctx in b["accept_gated"]:
        lim["accept"] = b["factor_accept"] * st["accept"]
        if stat["accept"] is None or stat["accept"] < lim["accept"]:
            fails.append("accept")
    return dict(passed=not fails, failed=fails, stat={k: (round(v, 5) if isinstance(v, float) else v)
                                                      for k, v in stat.items()}, limit=lim)


def judge(prefix, ctx, base=None):
    first = judge_set(prefix, ctx, SETS[ctx][0], base)
    if first["passed"]:
        return dict(passed=True, first=first)
    retest_files = glob.glob(f"{prefix}.{NAMES[ctx]}.snap.{SETS[ctx][1][0]}.lp.json")
    second = judge_set(prefix, ctx, SETS[ctx][1], base) if retest_files else None
    return dict(passed=bool(second and second["passed"]), first=first, retest=second)


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "failing":
    print(" ".join(c for c in SETS if not judge_set(sys.argv[2], c, SETS[c][0])["passed"]))
