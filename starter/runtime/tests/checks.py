"""Shared, fail-closed gates. Equality of numerical outputs is diagnostic only."""
import json
import math
from pathlib import Path


def thresholds(context):
    return json.loads(Path(__file__).with_name("thresholds.json").read_text())["contexts"][str(context)]["values"]


def free_running_ok(fr, tol):
    if not fr.get("evaluable", True):
        return False
    if fr.get("passed"):
        return True
    gaps = [fr.get("ours_gap_to_ref_topN"), fr.get("ref_gap_to_ours_topN")]
    return all(isinstance(x, (int, float)) and math.isfinite(x) and x <= tol for x in gaps)


def distribution_check(report, th):
    tf = report.get("teacher_forced", {})
    checks = {}
    for name, key, lower in (("tf_kl_mean", "kl_mean", False), ("tf_kl_p99", "kl_p99", False),
                             ("tf_top1_all", "top1_agree", True),
                             ("tf_top1_confident", "top1_agree_confident", True)):
        value = tf.get(key)
        ok = isinstance(value, (int, float)) and math.isfinite(value)
        checks[name] = [value, th[name], bool(ok and (value >= th[name] if lower else 0 <= value <= th[name]))]
    ac = report.get("tf_accept", {})
    value = ac.get("mean")
    checks["tf_accept"] = [value, th["tf_accept_min"], isinstance(value, (int, float)) and math.isfinite(value)
                           and value >= th["tf_accept_min"] and bool(ac.get("per_round"))]
    checks["coverage"] = [tf.get("n"), th.get("min_positions", 1),
                           tf.get("n", 0) >= th.get("min_positions", 1) and tf.get("n_confident", 0) > 0
                           and tf.get("valid", True) and report.get("complete", True)]
    fr = report.get("free_running", {})
    checks["free_running"] = [fr, th["fr_near_tie_tol"], free_running_ok(fr, th["fr_near_tie_tol"])]
    # report only (as in the official T1.3, TESTS.md): top-1 agreement and free-running top-N compare the tokens
    # with SGLang's, another bf16 implementation, not a golden; a near-tie flip is not an error
    judged = {k: c for k, c in checks.items() if k not in REPORT_ONLY}
    return dict(passed=all(c[2] for c in judged.values()), checks=checks, report_only=sorted(REPORT_ONLY),
                n_tf=tf.get("n", 0), n_confident=tf.get("n_confident", 0))


REPORT_ONLY = {"tf_top1_all", "tf_top1_confident", "free_running"}


ACCEPT_REPEAT_SLACK = 0.19  # each repeat's acceptance >= tf_accept_min - this (about 2 x the per-job sd at 1242)


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def pooled_distribution_check(reports, th, repeats):
    """Distribution gate over the `repeats` teacher-forced jobs of one context and start path (gate v2a).

    Only the two tail-driven statistics are computed on the repeats together: KL p99 over the pooled positions
    (against tf_kl_p99_pooled, calibrated on pooled baseline positions, not the per-job tf_kl_p99) and
    draft acceptance over the pooled rounds.  A change of rounding or summation order flips a few near-tie routing /
    top-k decisions; on ~300 positions those few positions decide one repeat's p99 (run8 ck2: 8192 own KL p99
    0.33 / 0.18 / 3.21 per repeat, 0.57 pooled, threshold 1.84), and one repeat's acceptance over ~50 rounds has a
    per-job sd of ~0.1 (run8 ck6: 1.66 on one 1242 repeat, 1.85 pooled, threshold 1.709).
    Every repeat must still pass, on its own and with the v1 thresholds: KL mean and coverage (top-1 and free-running
    are report only, REPORT_ONLY), plus acceptance >= tf_accept_min - ACCEPT_REPEAT_SLACK.  The thresholds are calibrated per job
    (tests/calibrate.py); pooling is applied only where the per-job tail is the problem.  A missing, malformed or
    non-finite repeat fails.  See docs/threshold_v2_proposal.md."""
    kl, accept, per = [], [], []
    padded = (list(reports) + [None] * repeats)[:repeats]
    for report in padded:
        if not isinstance(report, dict) or not report:
            per.append(dict(passed=False, why="missing"))
            continue
        one = distribution_check(report, th)["checks"]
        tf = report.get("teacher_forced", {})
        pk = tf.get("per_position_kl") if isinstance(tf, dict) else None
        lists_ok = (isinstance(pk, list) and len(pk) == tf.get("n", -1) and len(pk) > 0 and all(_finite(x) for x in pk))
        acc = (report.get("tf_accept") or {}).get("per_round") if isinstance(report.get("tf_accept"), dict) else None
        acc_ok = isinstance(acc, list) and len(acc) > 0 and all(_finite(x) for x in acc)
        acc_mean = sum(acc) / len(acc) if acc_ok else None
        hard = dict(coverage=one["coverage"][2], tf_kl_mean=one["tf_kl_mean"][2], per_position_kl=bool(lists_ok),
                    accept_floor=bool(acc_ok and acc_mean >= th["tf_accept_min"] - ACCEPT_REPEAT_SLACK))
        per.append(dict(passed=all(hard.values()), hard=hard, kl_p99=tf.get("kl_p99"), accept=acc_mean))
        if lists_ok:
            kl += [float(x) for x in pk]
        if acc_ok:
            accept += [float(x) for x in acc]
    n = len(kl)
    p99 = sorted(kl)[int(0.99 * (n - 1))] if n else None
    acc_pooled = sum(accept) / len(accept) if accept else None
    checks = dict(
        # pooled positions -> pooled-calibrated threshold (thresholds.json tf_kl_p99_pooled); missing key fails
        tf_kl_p99=[p99, th.get("tf_kl_p99_pooled"), bool(_finite(p99) and _finite(th.get("tf_kl_p99_pooled"))
                                                         and 0 <= p99 <= th["tf_kl_p99_pooled"])],
        tf_accept=[acc_pooled, th["tf_accept_min"], bool(_finite(acc_pooled) and acc_pooled >= th["tf_accept_min"])],
        repeats=[[p["passed"] for p in per], repeats, len(per) == repeats and all(p["passed"] for p in per)])
    return dict(passed=all(c[2] for c in checks.values()), checks=checks, per_repeat=per,
                n_positions=n, n_rounds=len(accept))


def pool_keys():
    keys = [f"target.kv.swa_kv_pool.kv_buffer[{i}]" for i in range(40)]
    keys += ["target.kv.kv_pools{1}.kv_buffer[0]", "target.kv.index_pools{1}.index_k_with_scale_buffer[0]"]
    for k, layer in enumerate((2, 8, 14)):
        keys += [f"target.kv.kv_pools{{2}}.kv_buffer[{k}]",
                 f"target.kv.index_pools{{2}}.index_k_with_scale_buffer[{k}]",
                 f"target.kv.compress_state_pools[{layer}].kv_score_buffer.kv_score"]
    keys += [f"draft.kv.swa_kv_pool.kv_buffer[{i}]" for i in range(3)]
    return keys


def state_check(own, baseline=None):
    """Four ranks; compare norm error to max(one storage step, 2 x reference A/B error).

    No candidate-dependent calibration. Reference A/B uses the identical decoder.
    Sequence length/history are structural inputs, not numerical model outputs.
    """
    result = {}
    require_baseline = baseline is not None
    baseline = baseline if require_baseline else [{} for _ in range(4)]
    if len(own) != 4 or len(baseline) != 4:
        return dict(passed=False, why="expected four ranks", pools={})
    for rank, (values, ab) in enumerate(zip(own, baseline)):
        values, ab = values or {}, ab or {}
        for key in pool_keys():
            v, b = values.get(key, {}), ab.get(key, {})
            err, norm, floor = (v.get(k) for k in ("error_norm", "reference_norm", "roundoff_norm"))
            valid = v.get("valid", False) and not v.get("n_missing", 0) and not v.get("n_extra", 0)
            valid &= all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0 for x in (err, norm, floor))
            ab_error = 0.0
            if require_baseline:
                valid &= b.get("valid", False) and not b.get("n_missing", 0) and not b.get("n_extra", 0)
                ab_error = b.get("error_norm")
                ab_norm = b.get("reference_norm")
                valid &= all(isinstance(x, (int, float)) and math.isfinite(x) for x in (ab_error, ab_norm))
                if valid:
                    ab_error = ab_error / ab_norm * norm if ab_norm > 0 else ab_error
                else:
                    ab_error = float("inf")
            limit = max(floor, 2 * ab_error) if valid else None
            result[f"rank{rank}:{key}"] = dict(passed=bool(valid and err <= limit), error_norm=err,
                                               threshold=limit, exact_report_only=v.get("exact"))
        for key in ("seq_len", "target.engram_history"):
            result[f"rank{rank}:{key}"] = dict(passed=values.get(key, {}).get("valid", False))
    return dict(passed=all(v["passed"] for v in result.values()), pools=result)
