"""Thresholds of the long-context correctness checks.

Thresholds come only from baseline spread, never from ours-vs-SGLang: the teacher-forced spread from two
teacher-forced passes of the starter's decode (SGLang has no teacher-forced mode), the prefill-state and free-running
spreads from two SGLang runs (A and B) of the same prompt.

Each check is applied to one job (one teacher-forced pass of ~300 positions, ~50 draft rounds), so thresholds come from
the spread of single baseline pairs (mean / sd / max over pairs):
  TF KL mean / p99      <= k * max over pairs                                            (k = 2; KL max reported only)
  TF top-1 (all)        >= mean - z * sd - 0.02                                          (z = 3.26)
  TF top-1 (ref margin > 1 nat)  >= min(0.99, mean - z * sd) - 0.01
                        (top-1 at ref margin > 2 nat reported only)
  TF draft acceptance   mean accepted drafts per round on the reference text (teacher-forced) >= mean - z * sd
                        (free-running accept is reported only: it mostly measures which text each run diverged into)
z = 3.26: one-sided normal quantile for a family-wise false-fail rate of 5% over 18 jobs x 5 checks.  The bounds on
the pooled statistic (bootstrap 95%) are computed too and reported only (pooled_rule_report_only).
  free-running          N = 5, near_tie_tol = largest boundary gap over the teacher-forced A-vs-B positions
  prefill state         checks.state_check: storage-step floor or 2 x independent SGLang A/B error

Teacher-forced A-vs-B: SGLang has no teacher-forced mode; the A-vs-B teacher-forced spread is two teacher-forced
runs of this decode, which uses SGLang's native top-k kernel (random output order) and reproduces SGLang's decode
bit for bit given the same order (order-injection check: with the same order, every layer input and the logits are bit-identical).

Gate v2a (2026-11-25): the thresholds stay per job, but at 1242 / 8192 / 32768 KL p99 and acceptance are judged
on the three repeats of a start path together (tests/checks.py pooled_distribution_check); KL mean and the top-1
rates are still judged per repeat.

usage: calibrate.py <runs dir> <prefix> [out.json]     (expects <prefix>.<n>.snap.r<k>.lp.json from tests/run_suite.sh)
       calibrate.py --recalibrate ...                   (threshold derivation from baseline runs, see recalibrate())"""
import json
import os
import random
import sys

K, TOP1_MARGIN, CONF_GATE, N_BOOT = 2.0, 0.02, 0.99, 2000


def boot(xs, stat, q):
    rnd = random.Random(0)
    n = len(xs)
    vals = sorted(stat([xs[rnd.randrange(n)] for _ in range(n)]) for _ in range(N_BOOT))
    return vals[int(q * (N_BOOT - 1))]


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def derive(lps):
    """Thresholds of one context from teacher-forced run-to-run pairs (list of compare_lp reports), by the rules above.
    Returns (thresholds, pooled run-to-run stats incl. n per metric)."""
    rrs = [r["teacher_forced_run_to_run"] for r in lps if r and "teacher_forced_run_to_run" in r]
    rr = dict(per_position_kl=sum((x["per_position_kl"] for x in rrs), []),
              per_position_agree=sum((x["per_position_agree"] for x in rrs), []),
              per_position_margin=sum((x["per_position_margin"] for x in rrs), []),
              max_boundary_gap=max(x["max_boundary_gap"] for x in rrs))
    rr.update(n=len(rr["per_position_kl"]), n_pairs=len(rrs), kl_mean=mean(rr["per_position_kl"]),
              kl_max=max(rr["per_position_kl"]),
              kl_p99=sorted(rr["per_position_kl"])[int(0.99 * (len(rr["per_position_kl"]) - 1))],
              top1_agree=mean([float(a) for a in rr["per_position_agree"]]),
              top1_agree_confident=mean([float(a) for a, m in zip(rr["per_position_agree"], rr["per_position_margin"]) if m > 1]))
    kl, ag = rr["per_position_kl"], rr["per_position_agree"]
    p99 = lambda xs: sorted(xs)[int(0.99 * (len(xs) - 1))]  # noqa: E731
    conf_rr = [float(a) for a, m in zip(ag, rr["per_position_margin"]) if m > 1.0]
    rr["n_confident"] = len(conf_rr)
    th = dict(
        tf_kl_mean=K * boot(kl, mean, 0.975),
        tf_kl_p99=K * boot(kl, p99, 0.975),
        tf_top1_all=boot([float(a) for a in ag], mean, 0.025) - TOP1_MARGIN,
        tf_top1_confident=min(CONF_GATE, boot(conf_rr, mean, 0.025)) - 0.01,
        fr_top_n=5,
        fr_near_tie_tol=rr["max_boundary_gap"],  # replaced by the frozen all-context value
    )
    accs = [(r["tf_accept"]["per_round"], r["tf_accept"]["per_round_b"]) for r in lps if r and r.get("tf_accept")]
    if accs:
        b = [float(x) for _, pb in accs for x in pb]
        a_ = [float(x) for pa, _ in accs for x in pa]
        th["tf_accept_min"] = boot(b, mean, 0.025) - K * abs(mean(a_) - mean(b))
        rr["n_accept_rounds"] = len(b)
    rr["pooled_rule_report_only"] = th
    # Per-job rule (gated): each check is applied to one job (~300 positions, ~50 rounds), so its threshold comes from
    # the spread of single baseline pairs, not from a bound on the pooled statistic:
    #   KL mean / p99 <= K * max over single pairs
    #   top-1 >= mean - Z_JOB * sd - TOP1_MARGIN;  top-1 (ref margin > 1 nat) >= min(CONF_GATE, mean - Z_JOB * sd) - 0.01
    #   TF draft accept >= mean - Z_JOB * sd                (mean / sd over single pairs)
    # Z_JOB = 3.26: one-sided normal quantile for a family-wise false-fail rate of 5% over 18 jobs x 5 checks.
    per = []
    for r in lps:
        if not r or "teacher_forced_run_to_run" not in r:
            continue
        t = r["teacher_forced_run_to_run"]
        k_, a_p, m_p = t["per_position_kl"], t["per_position_agree"], t["per_position_margin"]
        c_ = [float(a) for a, m in zip(a_p, m_p) if m > 1.0]
        acc = (r.get("tf_accept") or {}).get("per_round_b")
        per.append(dict(kl_mean=mean(k_), kl_p99=p99(k_), top1=mean([float(a) for a in a_p]),
                        conf=mean(c_) if c_ else None, accept=mean([float(x) for x in acc]) if acc else None))

    def lo(key):
        xs = [q[key] for q in per if q[key] is not None]
        mu = mean(xs)
        sd = (sum((x - mu) ** 2 for x in xs) / max(1, len(xs) - 1)) ** 0.5
        return mu - Z_JOB * sd

    th = dict(tf_kl_mean=K * max(q["kl_mean"] for q in per), tf_kl_p99=K * max(q["kl_p99"] for q in per),
              tf_top1_all=lo("top1") - TOP1_MARGIN, tf_top1_confident=min(CONF_GATE, lo("conf")) - 0.01,
              fr_top_n=5, fr_near_tie_tol=rr["max_boundary_gap"])
    if any(q["accept"] is not None for q in per):
        th["tf_accept_min"] = lo("accept")
    rr["per_pair"] = per
    return th, rr


Z_JOB = 3.26
POOLED_REPEATS = 3  # = tests/run_suite.sh repeats per long context


# Largest per-round sd of the teacher-forced accept count among the long contexts (job sd x sqrt(50 rounds); 1242:
# 26 baseline jobs, mean 2.027, sd 0.097 -> 0.686).  Measured 2026-11-22 from the calibration runs.
ACCEPT_SD_PER_ROUND = 0.686
SHORT_BASE_ACCEPT = 1.5  # every short baseline job (bit-identical pairs)


def short_prompt(own, long_ctx, rounds=6):
    """Short-prompt (T6, 31 positions, 6 draft rounds) thresholds.  Its own A/B pairs are bit-identical, so a rule
    derived from them alone would demand bit-exact output.  KL mean / p99 and top-1 (all) take the loosest calibrated
    long context (same model and decoder; 31 positions have a larger sampling spread than ~300): max KL, min top-1.
    Accept: the short baseline mean minus z x the long-context per-round spread scaled to `rounds` rounds; with 6
    rounds this check is weak by construction (the long contexts gate acceptance).  Confident top-1, coverage and
    free-running keep their own values."""
    v = dict(own["values"])
    longs = [c["values"] for c in long_ctx.values()]
    v["tf_kl_mean"] = max(c["tf_kl_mean"] for c in longs)
    v["tf_kl_p99"] = max(c["tf_kl_p99"] for c in longs)
    v["tf_top1_all"] = min(c["tf_top1_all"] for c in longs)
    v["tf_accept_min"] = SHORT_BASE_ACCEPT - Z_JOB * ACCEPT_SD_PER_ROUND / rounds ** 0.5
    return dict(values=v, n=own["n"],
                rule="loosest long-context KL mean / p99 and top-1 (all); accept from the long-context per-round spread")


def recalibrate(out_path, runs_dir, prefixes, tol):
    """Regenerate tests/thresholds.json from named baseline runs: every teacher-forced pair of every job of those
    runs at a context is pooled (files <prefix>.<n>.*.lp.json and <prefix>.<n>_L300.*.lp.json)."""
    import datetime
    import glob
    import subprocess
    ctx = {}
    for n in ("1242", "8192", "32768"):
        files = []
        for pre in prefixes:
            files += sorted(glob.glob(os.path.join(runs_dir, f"{pre}.{n}.*.lp.json")))
            files += sorted(glob.glob(os.path.join(runs_dir, f"{pre}.{n}_L300.*.lp.json")))
        lps = [load(f) for f in files]
        th, rr = derive(lps)
        th["min_positions"] = min(r["teacher_forced_run_to_run"]["n"] for r in lps)
        th["tf_kl_p99_pooled"] = rr["pooled_rule_report_only"]["tf_kl_p99"]  # gate v2a: pooled KL p99
        th["fr_near_tie_tol"] = tol
        ctx[n] = dict(values=th, n=dict(pairs=rr["n_pairs"], positions=rr["n"], confident_positions=rr["n_confident"],
                                        accept_rounds=rr.get("n_accept_rounds", 0)),
                      pooled_rule_report_only=rr["pooled_rule_report_only"],
                      baseline=dict(kl_mean=rr["kl_mean"], kl_p99=rr["kl_p99"], kl_max=rr["kl_max"],
                                    top1=rr["top1_agree"], top1_confident=rr["top1_agree_confident"],
                                    max_boundary_gap=rr["max_boundary_gap"]),
                      files=[os.path.basename(f) for f in files])
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.check_output(["git", "-C", here, "rev-parse", "--short", "HEAD"], text=True).strip()
        if subprocess.check_output(["git", "-C", here, "status", "--porcelain", "--", "."], text=True).strip():
            commit += " + uncommitted changes in tests/"
    except Exception:  # noqa: BLE001
        commit = "unknown"
    doc = dict(rules="thresholds per job (tests/calibrate.py derive); applied per repeat except KL p99 and TF accept, which are judged on the 3 repeats pooled (gate v2a, tests/checks.py): KL mean / p99 <= 2 x max over single baseline pairs; "
                     "top-1 >= mean - 3.26 sd - 0.02; top-1 at ref margin > 1 nat >= min(0.99, mean - 3.26 sd) - 0.01; "
                     "TF accept >= mean - 3.26 sd; prefill-state thresholds are not here (SGLang A/B dumps)",
               near_tie_tol=dict(value=tol, source="max boundary gap over the baseline pairs"),
               source_runs=list(prefixes), runs_dir=runs_dir, date=datetime.date.today().isoformat(), code_commit=commit,
               contexts=ctx)
    json.dump(doc, open(out_path + ".provenance.json", "w"), indent=1)  # source files / runs: kept bench-side
    published = dict(rules=doc["rules"], near_tie_tol=dict(value=tol),
                     contexts={n: dict(values=v["values"], n=v["n"]) for n, v in ctx.items()})
    previous = load(out_path) or {}
    if "10" in previous.get("contexts", {}):
        published["contexts"]["10"] = short_prompt(previous["contexts"]["10"], published["contexts"])
    json.dump(published, open(out_path, "w"), indent=1)
    return doc


def main():
    if sys.argv[1] == "--recalibrate":
        doc = recalibrate(sys.argv[2], sys.argv[3], sys.argv[4:], float(os.environ.get("NMB_FROZEN_NEAR_TIE_TOL", "2.375")))
        print(json.dumps({n: dict(v["values"], **v["n"]) for n, v in doc["contexts"].items()}, indent=1))
        return
    import glob
    from checks import distribution_check, pooled_distribution_check, thresholds
    directory, prefix = sys.argv[1:3]
    suffix = os.environ.get("CAL_SUFFIX", "")
    output = {}
    for context, name in (("10", "short"), ("1242", "1242" + suffix), ("8192", "8192" + suffix),
                          ("32768", "32768" + suffix), ("20000", "20000")):
        base = os.path.join(directory, f"{prefix}.{name}")
        th = thresholds(context if context != "20000" else "32768")
        result, counts = {}, {}
        for path in sorted(glob.glob(base + ".*.lp.json")):
            key = os.path.basename(path)[len(os.path.basename(base)) + 1:-len(".lp.json")]
            result[key] = distribution_check(load(path), th)
            count = counts.setdefault(key.split(".")[0], [0, 0])
            count[0] += result[key]["passed"]
            count[1] += 1
        # every job starts from the frozen-prefill snapshot (tests/snapshots.py); gate v2a judges the three repeats
        # of a calibrated context together (tests/checks.py pooled_distribution_check)
        pooled = {}
        if context in ("1242", "8192", "32768"):
            reps = [load(f"{base}.snap.r{k}.lp.json") for k in range(POOLED_REPEATS)]
            pooled["snap"] = pooled_distribution_check(reps, th, POOLED_REPEATS)
        # `ours` / `pass_counts` are the per-job verdicts (report only for 1242 / 8192 / 32768); tests/e2e.py judges T1.3
        # those contexts on `pooled`, the 10-token context on `ours`; 20000 is diagnostic.
        output[context] = dict(thresholds=th, ours=result, pooled=pooled, pass_counts=counts,
                               gated_by="pooled" if pooled else ("per_job" if context == "10" else "report_only"),
                               distribution_report_only=context == "20000")
    text = json.dumps(output, indent=1, allow_nan=False)
    print(text)
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
