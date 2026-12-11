"""Check all processed-weight shards without loading tensors or initializing CUDA.

Run with the task image's Python and dependencies. The frozen loader owns the key algorithm.
Exit 3 denotes an environment fault, including in a dry verifier run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def load_runtime(runtime):
    runtime = Path(runtime).resolve()
    sys.path.insert(0, str(runtime))
    from engine import weights
    import flashinfer
    import torch

    if Path(weights.__file__).resolve() != runtime / "engine/weights.py":
        raise ValueError("A different engine.weights is already imported")
    identity = dict(torch=torch.__version__, flashinfer=flashinfer.__version__, source_sha256={
        name: hashlib.sha256((runtime / "engine" / name).read_bytes()).hexdigest()
        for name in ("weights.py", "ckpt.py")
    })
    return weights, identity


def checkpoint_entries(checkpoint):
    return {p.name: dict(size=p.stat().st_size, mtime=int(p.stat().st_mtime))
            for p in sorted(Path(checkpoint).iterdir())}


def check(runtime, checkpoint, cache, world=4):
    if not checkpoint or not cache or cache == "0":
        raise ValueError("NMB_CKPT and a prebuilt NMB_WCACHE are required")
    weights, identity = load_runtime(runtime)
    root = Path(cache)
    ready = root / "READY.json"
    sizes = ({r["path"]: r["bytes"] for r in json.loads(ready.read_text())["files"]}
             if ready.is_file() else None)
    records, errors = [], []
    for rank in range(world):
        key = weights._cache_key(checkpoint, rank, world, None)
        relative = f"{key}/rank{rank}.pt"
        path = root / relative
        try:
            size = path.stat().st_size
            if not path.is_file() or size <= 0:
                raise ValueError("not a nonempty regular file")
            if sizes is not None and sizes.get(relative) != size:
                raise ValueError("size/path differs from READY.json")
            with path.open("rb") as stream:
                stream.read(1)
            records.append(dict(rank=rank, key=key, path=str(path), bytes=size))
        except (OSError, ValueError) as exc:
            errors.append(f"rank {rank}: {path}: {exc}")
    if errors:
        raise ValueError("Processed-weight cache is incomplete for this runtime; prepare a verified cache index "
                         "before starting the agent/verifier. " + "; ".join(errors))
    return dict(ok=True, runtime=identity, world=world, files=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime")
    parser.add_argument("--checkpoint", default=os.environ.get("NMB_CKPT"))
    parser.add_argument("--cache", default=os.environ.get("NMB_WCACHE"))
    parser.add_argument("--world", type=int, default=4)
    args = parser.parse_args()
    try:
        result = check(args.runtime, args.checkpoint, args.cache, args.world)
    except Exception as exc:
        print(json.dumps(dict(ok=False, infrastructure_error=str(exc))), flush=True)
        return 3
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
