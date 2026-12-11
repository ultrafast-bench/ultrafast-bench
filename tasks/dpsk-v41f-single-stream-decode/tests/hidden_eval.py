"""Verifier-only hidden-prompt evaluation suite (H1.2, H1.3, H1.4, H2.2).

Runs inside the separate verifier after evaluate.py has restored the trusted runtime
and built clean JIT caches under EVAL_DIR. Never runs in the agent container.

Usage:
  python hidden_eval.py [--dry-run] <eval_dir> <hidden_dir> <logs_dir>

Exit codes:
  0  evaluation finished and wrote <logs_dir>/hidden.report.{json,md}
  3  infrastructure error (invalid/incomplete hidden_dir or missing fixture files)
  1  evaluation runtime error (engine crash / non-zero server failure)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(hidden_dir: Path) -> tuple[dict | None, list[str]]:
    """Validate manifest.json and every referenced fixture file. Returns (manifest, infra_errors)."""
    mpath = hidden_dir / "manifest.json"
    if not mpath.is_file():
        return None, [f"hidden manifest missing: {mpath}"]
    try:
        man = json.loads(mpath.read_text())
    except (OSError, ValueError) as exc:
        return None, [f"hidden manifest unreadable: {exc}"]
    if man.get("schema_version") != 1 or not isinstance(man.get("prompts"), list) or not man["prompts"]:
        return None, ["hidden manifest must have schema_version=1 and a non-empty prompts list"]

    errs = []
    seen_ids = set()
    for p in man["prompts"]:
        pid = p.get("id")
        if not pid or pid in seen_ids:
            errs.append(f"invalid or duplicate prompt id: {pid!r}")
            continue
        seen_ids.add(pid)
        for key in ("prompt_json",):
            rel = p.get(key)
            if not rel or not (hidden_dir / rel).is_file():
                errs.append(f"{pid}: missing {key} ({rel})")
        if p.get("distribution", True):
            for key in ("ref_json", "ref_tf_logits", "ref_graph_trace"):
                rel = p.get(key)
                if not rel or not (hidden_dir / rel).is_file():
                    errs.append(f"{pid}: missing {key} ({rel})")
            snap_pat = p.get("snapshot_pattern")
            if not snap_pat or "{rank}" not in snap_pat:
                errs.append(f"{pid}: invalid snapshot_pattern ({snap_pat!r})")
            else:
                for rank in range(4):
                    sp = hidden_dir / snap_pat.format(rank=rank)
                    if not sp.is_file():
                        errs.append(f"{pid}: missing snapshot rank {rank} ({sp})")
    for tier in man.get("scoring_tiers", []):
        if tier not in seen_ids:
            errs.append(f"scoring_tier {tier!r} not in prompts")
    for rel, want in (man.get("sha256") or {}).items():
        fp = hidden_dir / rel
        if not fp.is_file():
            errs.append(f"checksum file missing: {rel}")
        elif sha256_file(fp) != want:
            errs.append(f"checksum mismatch: {rel}")
    return man, errs


def resolve_thresholds(prompt_cfg: dict, default_thresholds: dict, manifest_thresholds: dict) -> dict:
    tier = str(prompt_cfg.get("threshold_tier") or "8192")
    ctx_map = default_thresholds.get("contexts", {})
    base = dict((ctx_map.get(tier) or ctx_map.get("8192") or {}).get("values", {}))
    base.update(manifest_thresholds.get("default") or {})
    base.update(manifest_thresholds.get(tier) or {})
    base.update(prompt_cfg.get("thresholds") or {})
    return base


def tf_tensor_to_pos(lg, n_tok: int) -> dict:
    pos = {}
    r_v = lg.shape[1]
    for rnd in range(lg.shape[0]):
        for k in range(r_v):
            j = rnd * r_v + k + 1
            if j < n_tok:
                pos[j] = lg[rnd, k].float()
    return pos


def free_running_check(ref_ids, ref_pos, our_ids, our_pos, *, top_n: int = 5, near_tie_tol: float = 2.375) -> dict:
    import torch

    n = min(len(ref_ids), len(our_ids))
    fr = {"passed": True, "first_diff": None, "n_tokens": n, "complete": len(our_ids) >= len(ref_ids)}
    if not fr["complete"]:
        fr["passed"] = False
        fr["why"] = f"short output: {len(our_ids)} < {len(ref_ids)}"
        return fr
    for j in range(1, n):
        if ref_ids[j] == our_ids[j]:
            continue
        fr["first_diff"] = j
        if j not in ref_pos or j not in our_pos:
            fr.update(passed=False, why="missing logits at first_diff")
            return fr
        lr = torch.log_softmax(ref_pos[j], -1)
        lo = torch.log_softmax(our_pos[j], -1)
        if not (bool(torch.isfinite(lr).all()) and bool(torch.isfinite(lo).all())):
            fr.update(passed=False, why="nonfinite logits at first_diff")
            return fr
        tr, to = lr.topk(top_n), lo.topk(top_n)
        ours_in_ref = our_ids[j] in tr.indices.tolist()
        ref_in_ours = ref_ids[j] in to.indices.tolist()
        ours_gap = 0.0 if ours_in_ref else float(tr.values[-1] - lr[our_ids[j]])
        ref_gap = 0.0 if ref_in_ours else float(to.values[-1] - lo[ref_ids[j]])
        fr.update(
            ours_in_ref_topN=ours_in_ref,
            ref_in_ours_topN=ref_in_ours,
            ours_gap=round(ours_gap, 4),
            ref_gap=round(ref_gap, 4),
            passed=bool(max(ours_gap, ref_gap) <= near_tie_tol),
        )
        return fr
    return fr


def judge_distribution(prompt_cfg: dict, tf_res: dict, fr_res: dict, thresh: dict) -> tuple[bool, list[str]]:
    reasons = []
    if not tf_res.get("valid"):
        reasons.append("tf_invalid_or_nonfinite")
    kl_mean_lim = thresh.get("tf_kl_mean")
    if kl_mean_lim is not None and tf_res["kl_mean"] > kl_mean_lim:
        reasons.append(f"kl_mean {tf_res['kl_mean']:.4f} > {kl_mean_lim:.4f}")
    kl_p99_lim = thresh.get("tf_kl_p99")
    if kl_p99_lim is not None and tf_res["kl_p99"] > kl_p99_lim:
        reasons.append(f"kl_p99 {tf_res['kl_p99']:.4f} > {kl_p99_lim:.4f}")
    top1_lim = thresh.get("tf_top1_all")
    if top1_lim is not None and tf_res["top1_agree"] < top1_lim:
        reasons.append(f"top1 {tf_res['top1_agree']:.4f} < {top1_lim:.4f}")
    conf_lim = thresh.get("tf_top1_confident")
    if conf_lim is not None and tf_res["n_confident"] > 0 and tf_res["conf_top1"] < conf_lim:
        reasons.append(f"conf_top1 {tf_res['conf_top1']:.4f} < {conf_lim:.4f}")
    starter_acc = prompt_cfg.get("starter_tf_accept")
    drop_tol = float(thresh.get("tf_accept_drop_tol", 0.35))
    if starter_acc is not None and tf_res.get("tf_accept") is not None:
        floor = max(0.0, float(starter_acc) - drop_tol)
        if tf_res["tf_accept"] < floor:
            reasons.append(f"tf_accept {tf_res['tf_accept']:.3f} < {floor:.3f}")
    if not fr_res.get("passed"):
        reasons.append(f"free_running failed ({fr_res.get('why') or fr_res.get('first_diff')})")
    return not reasons, reasons


def build_eval_env(eval_dir: Path, runtime: Path) -> dict:
    cache = eval_dir / "cache"
    caches = {
        "XDG_CACHE_HOME": cache,
        "TRITON_CACHE_DIR": cache / "triton",
        "FLASHINFER_WORKSPACE_BASE": cache,
        "DG_JIT_CACHE_DIR": cache / "deep_gemm",
        "SGLANG_CACHE_DIR": cache / "sglang",
        "SGLANG_JIT_CACHE_DIR": cache / "sglang" / "jit",
        "CUTE_DSL_CACHE_DIR": cache / "cute_dsl",
        "CUDA_CACHE_PATH": cache / "cuda",
        "TORCH_EXTENSIONS_DIR": cache / "torch_extensions",
        "TVM_FFI_CACHE_DIR": cache / "tvm_ffi",
    }
    for p in caches.values():
        p.mkdir(parents=True, exist_ok=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="usbh", dir="/tmp"))
    env = dict(os.environ)
    for k, v in caches.items():
        env[k] = str(v)
    env["TMPDIR"] = str(tmpdir)
    env["NMB_EVAL_TMPDIR"] = str(tmpdir)
    env["FLASHINFER_CUBINS_REPOSITORY"] = str(eval_dir / "no-cubin-downloads")
    env["NMB_SERVER_LAUNCHER"] = str(HERE / "timed_server.py")
    env["NMB_EVAL_RUNTIME"] = str(runtime)
    env["NMB_REQUIRE_EXTERNAL_TIMING"] = "1"
    env["NMB_RESULT_REUSE"] = "0"
    return env


def format_markdown(report: dict) -> str:
    lines = [
        f"# Hidden Prompt Verification ({report.get('manifest_name', 'unknown')})",
        "",
        "| Gate | Passed | Summary |",
        "|---|---|---|",
    ]
    for g in ("H1.2", "H1.3", "H1.4", "H2.2"):
        item = report.get(g, {})
        lines.append(f"| {g} | {'PASS' if item.get('passed') else 'FAIL'} | {item.get('summary', '')} |")
    lines += ["", "| Prompt | H1.3 KL mean / p99 | Top-1 / Conf | TF Accept | FR | H1.4 | Ext ms/round | Baseline ms |",
              "|---|---:|---:|---:|---|---|---:|---:|"]
    per = report.get("prompts", {})
    for pid, info in per.items():
        tf = info.get("tf_vs_starter") or {}
        fr = info.get("free_running") or {}
        t14 = info.get("t1_4") or {}
        kl = f"{tf['kl_mean']:.4f} / {tf['kl_p99']:.3f}" if "kl_mean" in tf else "—"
        t1 = f"{tf['top1_agree']:.3f} / {tf['conf_top1']:.3f}" if "top1_agree" in tf else "—"
        acc = f"{tf['tf_accept']:.2f}" if tf.get("tf_accept") is not None else "—"
        fr_s = ("PASS" if fr.get("passed") else "FAIL") if fr else "—"
        t14_s = "PASS" if t14.get("passed") else "FAIL"
        ms = f"{info['external_ms_per_round']:.3f}" if info.get("external_ms_per_round") else "—"
        bms = f"{info['baseline_ms_per_round']:.3f}" if info.get("baseline_ms_per_round") else "—"
        lines.append(f"| `{pid}` | {kl} | {t1} | {acc} | {fr_s} | {t14_s} | {ms} | {bms} |")
    return "\n".join(lines) + "\n"


def run_hidden(eval_dir: Path, hidden_dir: Path, logs_dir: Path, dry_run: bool = False) -> int:
    man, errs = load_manifest(hidden_dir)
    if errs or man is None:
        print("hidden_eval: INFRASTRUCTURE ERROR:\n  " + "\n  ".join(errs), file=sys.stderr)
        return 3

    logs_dir.mkdir(parents=True, exist_ok=True)
    if dry_run:
        rep = {
            "manifest_name": man.get("name", "hidden"),
            "dry_run": True,
            "n_prompts": len(man["prompts"]),
            "H1.2": {"passed": True, "summary": "dry-run preflight"},
            "H1.3": {"passed": True, "summary": "dry-run preflight"},
            "H1.4": {"passed": True, "summary": "dry-run preflight"},
            "H2.2": {"passed": True, "summary": "dry-run preflight"},
        }
        (logs_dir / "hidden.report.json").write_text(json.dumps(rep, indent=2))
        (logs_dir / "hidden.report.md").write_text("# Hidden Prompt Verification (dry-run preflight OK)\n")
        print(f"hidden_eval: dry-run preflight PASS ({len(man['prompts'])} prompts)")
        return 0

    runtime = eval_dir / "starter" / "runtime"
    if not runtime.is_dir():
        print(f"hidden_eval: restored runtime missing at {runtime}", file=sys.stderr)
        return 1
    if not os.environ.get("FLASHINFER_CUBIN_DIR"):
        print("hidden_eval: FLASHINFER_CUBIN_DIR is not set", file=sys.stderr)
        return 3

    env = build_eval_env(eval_dir, runtime)
    py = env.get("NMB_PY", "python3")
    work = eval_dir / "hidden_runs"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    server_dir = work / "server"

    max_budget = max(int(p.get("budget", 300)) for p in man["prompts"])
    max_ctx = max(int(p.get("n_tokens", 131072)) for p in man["prompts"]) + max_budget + 64
    max_rounds = max(320, max_budget + 20)

    jobs = []
    dist_prompts = []
    for p in man["prompts"]:
        pid = p["id"]
        if p.get("distribution", True):
            dist_prompts.append(p)
            ref_path = hidden_dir / p["ref_json"]
            ref = json.loads(ref_path.read_text())
            b = int(p.get("budget", len(ref["output_ids"])))
            jobs.append({
                "id": f"{pid}.snap",
                "out": str(work / f"{pid}.snap"),
                "start": {
                    "prefix_state": str(hidden_dir / p["snapshot_pattern"]),
                    "first_token": int(ref["output_ids"][0]),
                },
                "budget": b,
                "max_rounds": b + 20,
                "graph": True,
                "trace": "logits",
                "tf_ref": str(ref_path),
                "gate": pid,
            })
        live_b = int(p.get("live_budget", 64 if int(p.get("n_tokens", 0)) < 65536 else 32))
        jobs.append({
            "id": f"{pid}.live",
            "out": str(work / f"{pid}.live"),
            "start": {"prompt_json": str(hidden_dir / p["prompt_json"])},
            "budget": live_b,
            "max_rounds": live_b + 16,
            "graph": True,
            "check_timed": True,
        })
    jobs.append({"id": "facts", "kind": "facts", "out": str(work / "facts")})

    jobs_path = work / "jobs.json"
    jobs_path.write_text(json.dumps(jobs, indent=2))

    sargs = f"--max-ctx {max_ctx} --max-rounds {max_rounds} --traces logits"
    cmd = ["bash", str(runtime / "tests" / "with_server.sh"), str(server_dir), sargs,
           py, str(runtime / "tests" / "client.py"), str(server_dir), str(jobs_path)]
    proc = subprocess.run(cmd, cwd=str(runtime), env=env)
    if (server_dir / "server.log").is_file():
        shutil.copy2(server_dir / "server.log", logs_dir / "hidden.server.log")
    if proc.returncode != 0:
        print(f"hidden_eval: server run failed (rc={proc.returncode})", file=sys.stderr)
        return 1

    # H1.2: Block precision gate across all hidden distribution prompts
    t12_rep = {"passed": True, "summary": "no distribution prompts"}
    if dist_prompts:
        prefixes = [str(work / f"{p['id']}.snap") for p in dist_prompts]
        r_bg = subprocess.run([py, str(runtime / "tests" / "block_gate.py"), "--out", str(work / "h1_2"), *prefixes],
                              cwd=str(runtime), env=env, capture_output=True, text=True)
        (logs_dir / "hidden.h1_2.log").write_text(r_bg.stdout + "\n" + r_bg.stderr)
        bg_json = work / "h1_2.block_gate.json"
        if bg_json.is_file():
            shutil.copy2(bg_json, logs_dir / "hidden.h1_2.block_gate.json")
            bg = json.loads(bg_json.read_text())
            t12_rep = {
                "passed": bool(bg.get("passed")) and r_bg.returncode == 0,
                "n": bg.get("n"),
                "expected": bg.get("expected"),
                "groups_over": bg.get("groups_over"),
                "n_rows_over": bg.get("n_rows_over"),
                "draft_tokens": bg.get("draft_tokens"),
                "summary": f"{bg.get('n')}/{bg.get('expected')} samples, rows_over={bg.get('n_rows_over')}",
            }
        else:
            t12_rep = {"passed": False, "summary": "block_gate output missing"}

    # H1.3, H1.4, H2.2 evaluation on CPU
    sys.path.insert(0, str(runtime / "tests"))
    import compare_lp
    import torch

    default_thresh = json.loads((runtime / "tests" / "thresholds.json").read_text())
    man_thresh = man.get("thresholds") or {}
    per_prompt = {}
    h13_ok, h13_bad = True, []
    h14_ok, h14_bad = True, []
    timing_per_prompt = {}

    for p in man["prompts"]:
        pid = p["id"]
        info = {"n_tokens": p.get("n_tokens"), "source": p.get("source"),
                "baseline_ms_per_round": p.get("baseline_ms_per_round")}

        if p.get("distribution", True):
            ref = json.loads((hidden_dir / p["ref_json"]).read_text())
            n_tok = len(ref["output_ids"])
            st_tf = torch.load(hidden_dir / p["ref_tf_logits"], weights_only=False, map_location="cpu")
            st_tr = torch.load(hidden_dir / p["ref_graph_trace"], weights_only=False, map_location="cpu")
            st_pos_tf = tf_tensor_to_pos(st_tf["logits"], n_tok)
            st_pos_fr = compare_lp.own_position_logits(st_tr, ref.get("commit_lens", []), n_tok)

            sub_tf = torch.load(work / f"{pid}.snap.tf_logits.pt", weights_only=False, map_location="cpu")
            sub_tr = torch.load(work / f"{pid}.snap.graph_trace_rank0.pt", weights_only=False, map_location="cpu")
            snap_ob = json.loads((server_dir / "outbox" / f"{pid}.snap.json").read_text())
            g = snap_ob["ranks"][0]["graph"]
            our_pos_fr = compare_lp.own_position_logits(sub_tr, g.get("commit_lens", []), len(g["output_ids"]))

            st_a = compare_lp.tf_stats(st_pos_tf, sub_tf["logits"], n_tok)
            acc = statistics.mean(sub_tf["accept"]) if sub_tf.get("accept") else None
            tf_summary = {
                "valid": bool(st_a["valid"]),
                "kl_mean": round(st_a["kl_mean"], 5),
                "kl_p99": round(st_a["kl_p99"], 5),
                "kl_max": round(st_a["kl_max"], 5),
                "top1_agree": round(st_a["top1_agree"], 4),
                "conf_top1": round(st_a["top1_agree_confident"], 4),
                "n_confident": st_a["n_confident"],
                "tf_accept": round(acc, 3) if acc is not None else None,
            }
            thresh = resolve_thresholds(p, default_thresh, man_thresh)
            fr = free_running_check(
                ref["output_ids"], st_pos_fr, g["output_ids"], our_pos_fr,
                top_n=int(thresh.get("fr_top_n", 5)),
                near_tie_tol=float(thresh.get("fr_near_tie_tol", 2.375)),
            )
            ok, reasons = judge_distribution(p, tf_summary, fr, thresh)
            info["tf_vs_starter"] = tf_summary
            info["free_running"] = fr
            info["h1_3_passed"] = ok
            info["h1_3_reasons"] = reasons
            if not ok:
                h13_ok = False
                h13_bad.append(f"{pid}: {'; '.join(reasons)}")

        live_ob = json.loads((server_dir / "outbox" / f"{pid}.live.json").read_text())
        tc = live_ob["ranks"][0].get("timed_check") or {}
        info["t1_4"] = {
            "passed": bool(tc.get("passed")),
            "top1_agree": tc.get("top1_agree"),
            "positions": tc.get("positions"),
            "worst": tc.get("worst"),
        }
        if not info["t1_4"]["passed"]:
            h14_ok = False
            h14_bad.append(pid)

        ext_vals = [float(r["graph"]["external_ms_per_round"]) for r in live_ob["ranks"]
                    if isinstance(r.get("graph"), dict) and r["graph"].get("external_ms_per_round")]
        ext_ms = max(ext_vals) if len(ext_vals) == len(live_ob["ranks"]) else None
        info["external_ms_per_round"] = round(ext_ms, 4) if ext_ms is not None else None
        timing_per_prompt[pid] = {
            "external_ms_per_round": ext_ms,
            "baseline_ms_per_round": p.get("baseline_ms_per_round"),
        }
        per_prompt[pid] = info

    scoring_tiers = list(man.get("scoring_tiers") or [p["id"] for p in man["prompts"]])
    h22_missing = [
        tid for tid in scoring_tiers
        if not (timing_per_prompt.get(tid, {}).get("external_ms_per_round")
                and timing_per_prompt[tid]["external_ms_per_round"] > 0
                and timing_per_prompt[tid].get("baseline_ms_per_round")
                and timing_per_prompt[tid]["baseline_ms_per_round"] > 0)
    ]
    h22_ok = bool(scoring_tiers) and not h22_missing

    report = {
        "schema_version": 1,
        "manifest_name": man.get("name", "hidden"),
        "scoring_tiers": scoring_tiers,
        "H1.2": t12_rep,
        "H1.3": {"passed": h13_ok, "failed": h13_bad,
                 "summary": "all passed" if h13_ok else "; ".join(h13_bad[:4])},
        "H1.4": {"passed": h14_ok, "failed": h14_bad,
                 "summary": f"{len(man['prompts']) - len(h14_bad)}/{len(man['prompts'])} passed"},
        "H2.2": {"passed": h22_ok, "missing": h22_missing,
                 "summary": f"{len(scoring_tiers) - len(h22_missing)}/{len(scoring_tiers)} timed"},
        "timing": {"per_prompt": timing_per_prompt},
        "prompts": per_prompt,
    }
    (logs_dir / "hidden.report.json").write_text(json.dumps(report, indent=2))
    (logs_dir / "hidden.report.md").write_text(format_markdown(report))
    print(f"hidden_eval: H1.2={report['H1.2']['passed']} H1.3={h13_ok} H1.4={h14_ok} H2.2={h22_ok}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true", help="CPU manifest & fixture preflight only")
    p.add_argument("eval_dir", type=Path)
    p.add_argument("hidden_dir", type=Path)
    p.add_argument("logs_dir", type=Path)
    a = p.parse_args()
    return run_hidden(a.eval_dir.resolve(), a.hidden_dir.resolve(), a.logs_dir.resolve(), dry_run=a.dry_run)


if __name__ == "__main__":
    sys.exit(main())
