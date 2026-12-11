"""Stage Hugging Face benchmark data and checkpoint directly into a Modal Volume v2.

Runs inside a CPU-only Modal container (no GPU, no local disk or uplink bottleneck):
  1. Downloads the HF benchmark dataset (reference_data/, flashinfer_cubins/*.tar, MANIFEST.json, restore.sh)
     into the target Modal Volume mounted at /data.
  2. Runs restore.sh in place to unpack cubins and verify SHA-256 checksums against MANIFEST.json.
  3. Optionally downloads the model checkpoint (deepseek-ai/DeepSeek-V4.1-Flash) into /data/ckpt.
  4. Optionally runs a short GPU sandbox on the task image (FlashInfer block_scale_interleave
     needs CUDA) using packaging/build_weight_cache.py to prebuild /data/weights_cache + READY.json.

Usage:
  bash scripts/run/harbor_modal.sh stage-hf --volume ufb-data --plan
  bash scripts/run/harbor_modal.sh stage-hf --volume ufb-data-smoke \\
      --allow-pattern MANIFEST.json --allow-pattern restore.sh --skip-model --skip-restore
  bash scripts/run/harbor_modal.sh stage-hf --volume ufb-data --build-weights-cache --image <ghcr-digest>
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from ultrafast_bench.modal import config

DEFAULT_DATASET = "A-suozhang/ultrafast-bench-data"
DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
DOWNLOAD_CPU = 8
DOWNLOAD_MEM_MIB = 16 * 1024
DOWNLOAD_TIMEOUT = 7200
CACHE_CPU = 16
CACHE_MEM_MIB = 256 * 1024
CACHE_TIMEOUT = 1800
CACHE_GPUS = 4
ROOT = Path(__file__).resolve().parents[3]
STARTER_RUNTIME = ROOT / "starter/runtime"
BUILDER_SCRIPT = ROOT / "src/ultrafast_bench/packaging/build_weight_cache.py"
WCACHE_CHECK_SCRIPT = ROOT / "tasks/dpsk-v41f-single-stream-decode/tests/weight_cache.py"
MOUNT_PATH = "/data"

DOWNLOAD_SCRIPT = r"""
import json, os, subprocess, sys, time
from pathlib import Path
from huggingface_hub import snapshot_download

cfg = json.loads(sys.argv[1])
root = Path(cfg["mount"])
started = time.time()
summary = {"dataset_repo": cfg["dataset_repo"], "model_repo": None if cfg["skip_model"] else cfg["model_repo"], "steps": []}

t0 = time.time()
kwargs = {"repo_id": cfg["dataset_repo"], "repo_type": "dataset", "local_dir": str(root)}
if cfg["allow_patterns"]:
    kwargs["allow_patterns"] = cfg["allow_patterns"]
if cfg["dataset_revision"]:
    kwargs["revision"] = cfg["dataset_revision"]
snapshot_download(**kwargs)
summary["steps"].append({"step": "download_dataset", "seconds": round(time.time() - t0, 2)})

if not cfg["skip_restore"]:
    restore = root / "restore.sh"
    if not restore.is_file():
        raise FileNotFoundError(f"Missing {restore} after dataset download")
    t0 = time.time()
    subprocess.run(["bash", str(restore), str(root)], check=True)
    if cfg["prune_tars"]:
        for tar in (root / "flashinfer_cubins").glob("*.tar"):
            tar.unlink()
    summary["steps"].append({"step": "restore_and_verify", "seconds": round(time.time() - t0, 2)})

if not cfg["skip_model"]:
    t0 = time.time()
    mkwargs = {"repo_id": cfg["model_repo"], "repo_type": "model", "local_dir": str(root / "ckpt")}
    if cfg["model_revision"]:
        mkwargs["revision"] = cfg["model_revision"]
    snapshot_download(**mkwargs)
    summary["steps"].append({"step": "download_model", "seconds": round(time.time() - t0, 2)})

summary["total_seconds"] = round(time.time() - started, 2)
print("STAGE_HF_RESULT " + json.dumps(summary), flush=True)
"""

PRELOAD_SCRIPT = r"""
import json, os, subprocess, sys, time
from pathlib import Path

cfg = json.loads(sys.argv[1])
t0 = time.time()
env = {
    **os.environ,
    "NMB_CKPT": cfg["mount"] + "/ckpt",
    "NMB_WCACHE": cfg["mount"] + "/weights_cache",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}
Path(env["NMB_WCACHE"]).mkdir(parents=True, exist_ok=True)
cmd = [
    cfg["python"],
    cfg["builder_script"],
    "--runtime", cfg["runtime_dir"],
    "--checkpoint", env["NMB_CKPT"],
    "--output", env["NMB_WCACHE"],
    "--weight-cache-script", cfg["check_script"],
    "--world", "4",
]
if cfg.get("parallel"):
    cmd.append("--parallel")
subprocess.run(cmd, env=env, check=True)
print("STAGE_WCACHE_RESULT " + json.dumps({"seconds": round(time.time() - t0, 2)}), flush=True)
"""


def estimate_cost_usd(*, cpu: int, mem_mib: int, seconds: int, gpus: int = 0) -> float:
    return seconds * (
        config.RATES["gpu"] * gpus
        + config.RATES["cpu"] * cpu
        + config.RATES["memory_gib"] * (mem_mib / 1024.0)
    )


def build_plan(args: argparse.Namespace) -> dict:
    download_max = estimate_cost_usd(cpu=args.cpu, mem_mib=args.memory_mib, seconds=args.timeout)
    typical_seconds = 60 if args.allow_patterns else (900 if args.skip_model else 2400)
    download_est = estimate_cost_usd(cpu=args.cpu, mem_mib=args.memory_mib, seconds=typical_seconds)
    steps = [
        {
            "step": "hf_to_volume",
            "gpu": None,
            "cpu": args.cpu,
            "memory_mib": args.memory_mib,
            "timeout_sec": args.timeout,
            "estimated_usd": round(download_est, 4),
            "upper_bound_usd": round(download_max, 4),
            "dataset_repo": args.dataset_repo,
            "model_repo": None if args.skip_model else args.model_repo,
            "allow_patterns": args.allow_patterns,
            "run_restore": not args.skip_restore,
        }
    ]
    if args.build_weights_cache:
        cache_gpus = int(args.cache_gpus)
        gpu_type = getattr(args, "gpu_type", None) or config.GPU_TYPE
        est_sec = 240 if cache_gpus >= 4 else 900
        cache_max = estimate_cost_usd(cpu=CACHE_CPU, mem_mib=CACHE_MEM_MIB, seconds=CACHE_TIMEOUT, gpus=cache_gpus)
        cache_est = estimate_cost_usd(cpu=CACHE_CPU, mem_mib=CACHE_MEM_MIB, seconds=est_sec, gpus=cache_gpus)
        steps.append(
            {
                "step": "build_weights_cache",
                "gpu": f"{gpu_type}:{cache_gpus}",
                "cpu": CACHE_CPU,
                "memory_mib": CACHE_MEM_MIB,
                "timeout_sec": CACHE_TIMEOUT,
                "estimated_usd": round(cache_est, 4),
                "upper_bound_usd": round(cache_max, 4),
                "image": args.image,
            }
        )
    return {
        "volume": args.volume,
        "environment": args.env,
        "mount_path": MOUNT_PATH,
        "hf_secret": args.hf_secret,
        "steps": steps,
        "estimated_total_usd": round(sum(s["estimated_usd"] for s in steps), 4),
    }


def _hf_image(modal_mod):
    return (
        modal_mod.Image.debian_slim(python_version="3.12")
        .pip_install("huggingface_hub>=0.27", "hf_transfer")
        .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONUNBUFFERED": "1"})
    )


def _exec_in_sandbox(sandbox, argv: list[str], *, timeout: int) -> str:
    process = sandbox.exec(*argv, timeout=timeout)
    lines = []
    for line in process.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(line)
    rc = process.wait()
    if rc != 0:
        err = process.stderr.read() if hasattr(process, "stderr") and process.stderr else ""
        raise RuntimeError(f"Modal sandbox command failed (rc={rc}): {err.strip()}")
    return "".join(lines)


def run_stage(args: argparse.Namespace) -> dict:
    if args.build_weights_cache and not args.image:
        raise ValueError("--build-weights-cache requires --image <ghcr-image-or-digest>")

    import modal

    app = modal.App.lookup("ultrafast-bench-stage-hf", environment_name=args.env, create_if_missing=True)
    volume = modal.Volume.from_name(args.volume, environment_name=args.env, create_if_missing=True, version=2)
    volume.hydrate()

    secrets = []
    if args.hf_secret:
        secrets.append(modal.Secret.from_name(args.hf_secret, environment_name=args.env, required_keys=["HF_TOKEN"]))

    payload = {
        "mount": MOUNT_PATH,
        "dataset_repo": args.dataset_repo,
        "dataset_revision": args.dataset_revision,
        "model_repo": args.model_repo,
        "model_revision": args.model_revision,
        "allow_patterns": args.allow_patterns,
        "skip_model": args.skip_model,
        "skip_restore": args.skip_restore,
        "prune_tars": not args.keep_tars,
    }

    image = _hf_image(modal)
    box = modal.Sandbox.create(
        "sleep",
        "infinity",
        app=app,
        image=image,
        cpu=args.cpu,
        memory=args.memory_mib,
        timeout=args.timeout,
        volumes={MOUNT_PATH: volume},
        secrets=secrets,
    )
    try:
        output = _exec_in_sandbox(box, ["python", "-c", DOWNLOAD_SCRIPT, json.dumps(payload)], timeout=args.timeout)
        if box.exec("sync", MOUNT_PATH, timeout=120).wait():
            raise RuntimeError("Could not confirm Modal Volume v2 sync before termination")
    finally:
        box.terminate(wait=True)

    stage_result = None
    for line in output.splitlines():
        if line.startswith("STAGE_HF_RESULT "):
            stage_result = json.loads(line.split(" ", 1)[1])

    wcache_result = None
    if args.build_weights_cache:
        pull_secrets = []
        if args.ghcr_secret:
            pull_secrets.append(
                modal.Secret.from_name(
                    args.ghcr_secret,
                    environment_name=args.env,
                    required_keys=["REGISTRY_USERNAME", "REGISTRY_PASSWORD"],
                )
            )
        task_image = (
            modal.Image.from_registry(args.image, secret=pull_secrets[0] if pull_secrets else None)
            .add_local_dir(str(STARTER_RUNTIME), "/opt/ufb/starter/runtime")
            .add_local_file(str(BUILDER_SCRIPT), "/opt/ufb/build_weight_cache.py")
            .add_local_file(str(WCACHE_CHECK_SCRIPT), "/opt/ufb/weight_cache.py")
        )
        cache_gpus = int(args.cache_gpus)
        gpu_type = getattr(args, "gpu_type", None) or config.GPU_TYPE
        cache_box = modal.Sandbox.create(
            "sleep",
            "infinity",
            app=app,
            image=task_image,
            gpu=f"{gpu_type}:{cache_gpus}",
            cpu=CACHE_CPU,
            memory=CACHE_MEM_MIB,
            timeout=CACHE_TIMEOUT,
            volumes={MOUNT_PATH: volume},
        )
        cache_cfg = {
            "mount": MOUNT_PATH,
            "python": "/opt/nmb/venv/bin/python",
            "builder_script": "/opt/ufb/build_weight_cache.py",
            "check_script": "/opt/ufb/weight_cache.py",
            "runtime_dir": "/opt/ufb/starter/runtime",
            "parallel": cache_gpus >= 4,
        }
        try:
            cout = _exec_in_sandbox(cache_box, ["python3", "-c", PRELOAD_SCRIPT, json.dumps(cache_cfg)], timeout=CACHE_TIMEOUT)
            if cache_box.exec("sync", MOUNT_PATH, timeout=120).wait():
                raise RuntimeError("Could not confirm weights_cache Volume sync before termination")
        finally:
            cache_box.terminate(wait=True)
        for line in cout.splitlines():
            if line.startswith("STAGE_WCACHE_RESULT "):
                wcache_result = json.loads(line.split(" ", 1)[1])

    entries = volume.listdir("/", recursive=True)
    receipt = {
        "volume": args.volume,
        "volume_id": volume.object_id,
        "environment": args.env,
        "files_count": len(entries),
        "total_bytes": sum(getattr(e, "size", 0) for e in entries),
        "stage": stage_result,
        "weights_cache": wcache_result,
        "completed_at": time.time(),
    }
    return receipt


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--volume", required=True, help="Target Modal Volume v2 name in your workspace")
    p.add_argument("--env", default=config.ENVIRONMENT, help="Modal environment name (default: main)")
    p.add_argument("--dataset-repo", default=DEFAULT_DATASET, help="Hugging Face dataset repo ID")
    p.add_argument("--dataset-revision", default=None, help="Optional dataset git revision/commit")
    p.add_argument("--model-repo", default=DEFAULT_MODEL, help="Hugging Face model repo ID")
    p.add_argument("--model-revision", default=None, help="Optional model git revision/commit")
    p.add_argument("--allow-pattern", dest="allow_patterns", action="append", default=[],
                   help="Restrict dataset download to matching glob(s) (repeatable; useful for cheap smoke tests)")
    p.add_argument("--skip-model", action="store_true", help="Skip downloading the model checkpoint")
    p.add_argument("--skip-restore", action="store_true", help="Skip running restore.sh after dataset download")
    p.add_argument("--keep-tars", action="store_true", help="Keep flashinfer_cubins/*.tar after unpacking")
    p.add_argument("--hf-secret", default=None, help="Optional Modal Secret name containing HF_TOKEN (for private HF repos)")
    p.add_argument("--build-weights-cache", action="store_true",
                   help="Also build TP4 weights_cache + READY.json on a GPU Modal sandbox")
    p.add_argument("--cache-gpus", type=int, default=CACHE_GPUS,
                   help="Number of GPUs for --build-weights-cache (4=parallel ~4 min, 1=sequential; default: 4)")
    p.add_argument("--gpu-type", default=config.GPU_TYPE,
                   help="Modal GPU SKU for --build-weights-cache (or set UFB_MODAL_GPU)")
    p.add_argument("--image", default=None, help="Task image ref (required with --build-weights-cache)")
    p.add_argument("--ghcr-secret", default=None, help="Optional Modal Secret for private registry pull")
    p.add_argument("--cpu", type=int, default=DOWNLOAD_CPU, help="CPU cores for download sandbox (default: 8)")
    p.add_argument("--memory-mib", type=int, default=DOWNLOAD_MEM_MIB, help="Memory MiB for download sandbox (default: 16384)")
    p.add_argument("--timeout", type=int, default=DOWNLOAD_TIMEOUT, help="Download sandbox timeout seconds (default: 7200)")
    p.add_argument("--plan", action="store_true", help="Print execution plan and estimated cost without calling Modal")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.plan:
        print(json.dumps(build_plan(args), indent=2))
        return 0
    receipt = run_stage(args)
    print(json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
