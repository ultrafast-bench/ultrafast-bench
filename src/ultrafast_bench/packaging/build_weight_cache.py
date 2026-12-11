"""Build and verify the TP=4 processed-weight cache (NMB_WCACHE) from a DeepSeek-V4.1-Flash checkpoint.

Uses the frozen starter/runtime/engine/weights.py loader so cache keys (which include
checkpoint file names, sizes, mtimes, torch/flashinfer versions, and weights.py source)
always match what the agent and separate verifier expect.

Run inside the task Docker image (needs CUDA for FlashInfer block_scale_interleave):
  python build_weight_cache.py --runtime /task/starter/runtime \
      --checkpoint /data/ckpt --output /data/weights_cache [--world 4] [--parallel]

Use --check-only (CPU-only, no CUDA required) to inspect cache keys and verify an existing cache.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def _import_weight_cache(check_script: Path | None):
    candidates = []
    if check_script is not None:
        candidates.append(check_script.resolve().parent)
    here = Path(__file__).resolve()
    if len(here.parents) >= 4:
        candidates.append(here.parents[3] / "tasks/dpsk-v41f-single-stream-decode/tests")
    for d in candidates:
        if (d / "weight_cache.py").is_file():
            sys.path.insert(0, str(d))
            import weight_cache
            return weight_cache
    raise FileNotFoundError("weight_cache.py not found; pass --weight-cache-script")


def expected_shards(weights_mod, checkpoint: Path, output: Path, world: int) -> list[dict]:
    out = []
    for rank in range(world):
        key = weights_mod._cache_key(str(checkpoint), rank, world, None)
        rel = f"{key}/rank{rank}.pt"
        path = output / rel
        exists = path.is_file() and path.stat().st_size > 0
        out.append({
            "rank": rank,
            "key": key,
            "path": rel,
            "abs_path": str(path),
            "exists": exists,
            "bytes": path.stat().st_size if exists else 0,
        })
    return out


def build_single_rank(runtime: Path, checkpoint: Path, output: Path, rank: int, world: int,
                      device_index: int, force: bool) -> dict:
    import gc
    import torch

    os.environ["NMB_WCACHE"] = str(output)
    os.environ["NMB_CKPT"] = str(checkpoint)
    sys.path.insert(0, str(runtime))
    from engine import weights

    key = weights._cache_key(str(checkpoint), rank, world, None)
    rel = f"{key}/rank{rank}.pt"
    target = output / rel
    if not force and target.is_file() and target.stat().st_size > 0:
        print(f"[rank{rank}] cache hit: {target} ({target.stat().st_size / 2**30:.1f} GiB)", flush=True)
        return {"rank": rank, "key": key, "path": rel, "bytes": target.stat().st_size}

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to build processed weights (FlashInfer block_scale_interleave)")

    torch.cuda.set_device(device_index)
    t0 = time.time()
    print(f"[rank{rank}] building processed weights on cuda:{device_index} -> {target}", flush=True)
    if force and target.exists():
        target.unlink()
    mw = weights.load_weights_cached(str(checkpoint), rank, world)
    del mw
    gc.collect()
    torch.cuda.empty_cache()
    if not target.is_file() or target.stat().st_size <= 0:
        raise RuntimeError(f"Expected weight shard was not written: {target}")
    size = target.stat().st_size
    print(f"[rank{rank}] built {target} ({size / 2**30:.1f} GiB) in {time.time() - t0:.1f}s", flush=True)
    return {"rank": rank, "key": key, "path": rel, "bytes": size}


def write_ready_json(output: Path, identity: dict, entries: dict, files: list[dict]) -> Path:
    report = {
        "version": 1,
        "runtime": identity,
        "checkpoint_entries": entries,
        "files": [
            {"rank": int(r["rank"]), "key": str(r["key"]), "path": str(r["path"]), "bytes": int(r["bytes"])}
            for r in sorted(files, key=lambda x: int(x["rank"]))
        ],
    }
    ready = output / "READY.json"
    tmp = output / f"READY.json.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    os.replace(tmp, ready)
    return ready


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runtime", type=Path, required=True, help="Path to frozen starter/runtime")
    ap.add_argument("--checkpoint", type=Path, required=True, help="Path to DeepSeek-V4.1-Flash checkpoint")
    ap.add_argument("--output", type=Path, required=True, help="Writable destination directory for weights_cache")
    ap.add_argument("--weight-cache-script", type=Path, default=None, help="Path to tasks/.../tests/weight_cache.py")
    ap.add_argument("--world", type=int, default=4, help="TP world size (default: 4)")
    ap.add_argument("--rank", type=int, default=None, help="Internal worker mode: build only this single rank")
    ap.add_argument("--device", type=int, default=0, help="CUDA device index for --rank worker mode")
    ap.add_argument("--parallel", action="store_true", help="Build all ranks in parallel across GPUs 0..world-1")
    ap.add_argument("--force", action="store_true", help="Rebuild even if rank shard already exists")
    ap.add_argument("--check-only", action="store_true", help="CPU-only: compute keys and verify existing cache")
    a = ap.parse_args(argv)

    runtime = a.runtime.resolve()
    checkpoint = a.checkpoint.resolve()
    output = a.output.resolve()
    if not (checkpoint / "config.json").is_file():
        raise SystemExit(f"Checkpoint config.json missing under {checkpoint}")

    # Worker mode: build a single rank and exit
    if a.rank is not None:
        build_single_rank(runtime, checkpoint, output, a.rank, a.world, a.device, a.force)
        return 0

    wc = _import_weight_cache(a.weight_cache_script)
    weights_mod, identity = wc.load_runtime(runtime)
    entries = wc.checkpoint_entries(checkpoint)
    shards = expected_shards(weights_mod, checkpoint, output, a.world)

    if a.check_only:
        summary = {"output": str(output), "checkpoint": str(checkpoint), "world": a.world, "shards": shards}
        try:
            verified = wc.check(runtime, checkpoint, output, a.world)
            summary["verified"] = True
            summary["ready_json"] = (output / "READY.json").is_file()
            print(json.dumps(summary, indent=2))
            return 0
        except Exception as exc:
            summary["verified"] = False
            summary["error"] = str(exc)
            print(json.dumps(summary, indent=2))
            return 3

    output.mkdir(parents=True, exist_ok=True)
    missing = [s for s in shards if a.force or not s["exists"]]
    if missing:
        import torch
        n_gpus = torch.cuda.device_count()
        if n_gpus <= 0:
            raise SystemExit("No CUDA GPU visible inside container; pass --gpus to Docker (1 GPU sequential or 4 GPUs parallel)")
        use_parallel = a.parallel or (n_gpus >= a.world and len(missing) > 1)
        if use_parallel and n_gpus >= a.world:
            print(f"Building {len(missing)} rank shard(s) in parallel across {a.world} GPUs...", flush=True)
            procs = []
            for s in missing:
                r = s["rank"]
                cmd = [sys.executable, str(Path(__file__).resolve()),
                       "--runtime", str(runtime), "--checkpoint", str(checkpoint), "--output", str(output),
                       "--world", str(a.world), "--rank", str(r), "--device", str(r)]
                if a.force:
                    cmd.append("--force")
                procs.append((r, subprocess.Popen(cmd)))
            failed = [(r, p.wait()) for r, p in procs]
            bad = [(r, rc) for r, rc in failed if rc != 0]
            if bad:
                raise SystemExit(f"Rank build failed: {bad}")
        else:
            print(f"Building {len(missing)} rank shard(s) sequentially on cuda:0...", flush=True)
            for s in missing:
                build_single_rank(runtime, checkpoint, output, s["rank"], a.world, 0, a.force)
    else:
        print(f"All {a.world} rank shards already exist under {output}; refreshing READY.json.", flush=True)

    # Refresh READY.json and run authoritative weight_cache.py verification
    final_shards = expected_shards(weights_mod, checkpoint, output, a.world)
    write_ready_json(output, identity, entries, final_shards)
    verified = wc.check(runtime, checkpoint, output, a.world)
    print("WEIGHT_CACHE_READY " + json.dumps(verified, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
