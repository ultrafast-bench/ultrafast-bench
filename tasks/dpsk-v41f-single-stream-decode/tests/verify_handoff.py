"""Evaluate each distinct handoff using the existing independent verifier. Only its rewards can win."""
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "trusted/starter/runtime/dev"))
import handoff

PUBLIC_LOGS = ("verifier.log", "evaluate.log", "all.report.json", "all.report.md", "failed_checks.json",
               "hidden.report.json", "hidden.report.md", "hidden_eval.log", "hidden.server.log",
               "hidden.h1_2.log", "hidden.h1_2.block_gate.json",
               "cubin_store.json", "trusted_check.json", "binary_scan.json", "static_rules.json",
               "frozen_diff.json", "trust")


def verify(task, logs, scratch):
    env = dict(os.environ, TASK_DIR=str(task), LOGS_DIR=str(logs), VERIFIER_TMP=str(scratch),
               USB_VERIFY_SINGLE="1", USB_HANDOFF_DIR="", USB_HANDOFF_EVAL=str(scratch / "eval"))
    timeout = int(os.environ.get("USB_SINGLE_VERIFIER_TIMEOUT", "14400"))
    with subprocess.Popen(["bash", str(HERE / "test.sh")], cwd=HERE, env=env, start_new_session=True) as proc:
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return None, "independent verifier timed out"
        finally:
            # A failed build or timeout can leave a child holding the GPU or writing reports.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    if rc or not (logs / "reward.json").is_file():
        return None, f"verifier exit {rc}, see {logs.name}/evaluate.log"
    reward = json.loads((logs / "reward.json").read_bytes())
    if (not isinstance(reward, dict) or not {"reward", "qualified"} <= reward.keys()
            or not all(type(v) in (int, float) and math.isfinite(v) for v in reward.values())):
        return None, "invalid independent reward"
    return reward, None


def evaluate_inputs(task, root, logs, runner):
    logs.mkdir(parents=True, exist_ok=True)
    # Root paths retain Harbor's original API. A retry must never publish stale measurements.
    previous = logs / "handoff.json"
    for name in PUBLIC_LOGS:
        p = logs / name
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        else:
            p.unlink(missing_ok=True)
    (logs / "reward.json").unlink(missing_ok=True)
    attempts = logs / "candidates"
    attempts.mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="evaluation-", dir=attempts))
    issues, entries, groups = [], [], {}
    with tempfile.TemporaryDirectory(dir=os.getenv("VERIFIER_TMP") or None) as temp:
        tmp = Path(temp)
        raw = task / "starter/runtime"
        raw_id = None
        if raw.is_dir():
            try:
                raw_id = handoff.snapshot(tmp / "raw-source", raw)
            except (OSError, ValueError) as exc:
                issues.append(f"raw source identity unavailable: {exc}")
        picks = handoff.latest_inputs(root, issues)
        try:
            final = handoff.read(root / "final.json")["commit"]
            picks.append(("final", final))
            if raw_id and raw_id != final:
                issues.append("collected final and uploaded runtime differ; both requested")
        except (OSError, ValueError, KeyError) as exc:
            issues.append(f"final source collection incomplete: {exc}")
        try:
            if handoff.file_sha256(root / "work.tar.gz") != handoff.read(root / "work.json")["sha256"]:
                raise ValueError("checksum mismatch")
        except (OSError, ValueError, KeyError) as exc:
            issues.append(f"workspace archive incomplete: {exc}")
        for role, commit in picks:
            if not isinstance(commit, str) or not handoff.ID.fullmatch(commit):
                issues.append(f"{role}: invalid source ID")
                continue
            if commit in groups:
                groups[commit]["roles"].append(role)
                continue
            dst = tmp / commit
            try:
                handoff.restore(root, commit, dst / "starter/runtime")
            except (OSError, ValueError) as exc:
                issues.append(f"{role} {commit}: {exc}")
                continue
            groups[commit] = dict(task=dst, roles=[role], commit=commit)
        if raw.is_dir():
            key = raw_id or "raw-unidentified"
            # Work/ is a separate audit artifact. When present in the original submission it
            # must still pass the original verifier's binary and static admission checks.
            has_extra = any((raw / n).exists() or (raw / n).is_symlink() for n in ("work", "runs", "cache"))
            if key in groups and not has_extra:
                groups[key]["roles"].append("raw")
            else:
                groups[key + ":raw"] = dict(task=task, roles=["raw"], commit=raw_id)
        else:
            issues.append("uploaded final runtime missing")
        for index, item in enumerate(groups.values()):
            out = run / f"{index:02d}-{item['commit'] or 'raw'}"
            out.mkdir()
            entry = dict(commit=item["commit"], roles=item["roles"], logs=str(out.relative_to(logs)))
            handoff.record(out / "source.json", **entry)
            entries.append(entry)
            try:
                with tempfile.TemporaryDirectory(dir=tmp) as scratch:
                    score, error = runner(item["task"], out, Path(scratch))
                if error:
                    raise ValueError(error)
                entry["score"] = score
            except (OSError, ValueError) as exc:
                entry["error"] = str(exc)
                issues.append(f"{item['roles']}: {exc}")
    scored = [e for e in entries if "score" in e]
    qualified = [e for e in scored if e["score"]["qualified"] == 1 and e["score"]["reward"] > 0]
    # A missing input is not a failing submission. Publish a real passing fallback if one exists.
    winner = max(qualified, key=lambda e: e["score"]["speedup_geomean"]) if qualified else (
        scored[0] if scored and (not issues or os.getenv("VERIFIER_EVAL_FLAGS") == "--dry-run") else None)
    if winner:
        for name in PUBLIC_LOGS:
            path = logs / winner["logs"] / name
            if not path.exists() or path.is_symlink():
                continue
            dest = logs / path.name
            if path.is_dir():
                shutil.copytree(path, dest, symlinks=True)
            else:
                shutil.copy2(path, dest)
    handoff.record(previous, candidates=entries, issues=issues, selected=winner and winner["logs"],
                   complete=not issues)
    if winner:
        (logs / "infrastructure_error.json").unlink(missing_ok=True)
        handoff.atomic(logs / "reward.json", (json.dumps(winner["score"], allow_nan=False) + "\n").encode())
        return 0
    handoff.record(logs / "infrastructure_error.json", infrastructure_error="incomplete handoff verification",
                   issues=issues)
    return 3


def evaluate(task, root, logs, runner=verify):
    if task != Path("/task") or os.getenv("USB_HANDOFF_EXPECTED") != "1" or not (task / "starter/runtime").is_dir():
        return evaluate_inputs(task, root, logs, runner)
    # This is Harbor's separate verifier container. Keep the uploaded tree as a private input.
    # Absolute runtime paths during a build must resolve to the same freshly restored evaluation copy as __file__.
    canonical = task / "starter/runtime"
    mounts = [Path(line.split()[4].replace("\\040", " ")) for line in Path("/proc/self/mountinfo").read_text().splitlines()]
    if any(m.is_relative_to(canonical) for m in mounts):
        # A site can bind-mount a submission. Never rearrange that host directory.
        def run_mounted(source, out, scratch):
            if "raw" in handoff.read(out / "source.json")["roles"]:
                return runner(source, out, scratch)
            return None, "cannot isolate the canonical runtime of a bind-mounted submission"
        return evaluate_inputs(task, root, logs, run_mounted)
    with tempfile.TemporaryDirectory(dir=canonical.parent) as temp:
        uploaded = Path(temp)
        saved = uploaded / "starter/runtime"
        saved.parent.mkdir()
        # OverlayFS may return EXDEV for a directory inherited from an image layer.
        shutil.move(str(canonical), saved)
        try:
            def run_with_canonical_path(source, out, scratch):
                canonical.symlink_to(scratch / "eval/starter/runtime", target_is_directory=True)
                try:
                    return runner(source, out, scratch)
                finally:
                    canonical.unlink()
            return evaluate_inputs(uploaded, root, logs, run_with_canonical_path)
        finally:
            shutil.move(str(saved), canonical)


if __name__ == "__main__":
    sys.exit(evaluate(*(Path(arg).resolve() for arg in sys.argv[1:])))
