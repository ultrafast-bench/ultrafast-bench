"""Read the processed-weight cache into the page cache before an engine maps it.

The engine loads its per-rank cache with torch.load(mmap=True), so a cold cache is read by page faults: on a
networked filesystem that can run at ~70 MB/s per rank (~30 min for 127.6 GiB),
while large sequential reads of the same filesystem run at 6 GB/s per stream.  Reading the files first, in large
parallel chunks, lets the later page faults hit the cache (a warm load took 174-190 s).  Pure performance: the files
are only read, nothing about the evaluation changes, and any failure is ignored.

    $NMB_PY preload_weights.py RUNTIME_DIR [--world 4] [--chunks 8] [--timeout 900]

RUNTIME_DIR is the runtime whose engine/weights.py computes the cache key (the evaluation copy).  Needs NMB_CKPT and
NMB_WCACHE; does nothing if the cache is disabled or a file is missing.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runtime")
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--chunks", type=int, default=8, help="parallel readers per file")
    ap.add_argument("--timeout", type=float, default=900.0, help="stop waiting after this many seconds")
    a = ap.parse_args()
    root, ckpt = os.environ.get("NMB_WCACHE", ""), os.environ.get("NMB_CKPT", "")
    if not root or root == "0" or not ckpt:
        print("preload: NMB_WCACHE / NMB_CKPT not set, nothing to do")
        return 0
    sys.path.insert(0, os.path.abspath(a.runtime))
    from engine.weights import _cache_key  # same key the engine computes (frozen weights.py / ckpt.py)

    files = [os.path.join(root, _cache_key(ckpt, r, a.world, None), f"rank{r}.pt") for r in range(a.world)]
    files = [f for f in files if os.path.isfile(f)]
    if not files:
        print("preload: no cached weight files for this runtime, nothing to do")
        return 0

    done = [0]
    lock = threading.Lock()

    def read(path: str, off: int, n: int) -> None:
        try:
            with open(path, "rb", buffering=0) as h:
                h.seek(off)
                while n > 0:
                    b = h.read(min(64 << 20, n))
                    if not b:
                        break
                    n -= len(b)
                    with lock:
                        done[0] += len(b)
        except OSError as e:
            print(f"preload: {path}: {e}")

    total, threads = 0, []
    for f in files:
        size = os.path.getsize(f)
        total += size
        step = -(-size // a.chunks)
        for k in range(a.chunks):
            t = threading.Thread(target=read, args=(f, k * step, max(0, min(step, size - k * step))), daemon=True)
            threads.append(t)
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join(max(0.0, a.timeout - (time.time() - t0)))
    dt = time.time() - t0
    print(f"preload: {len(files)} files, {done[0] / 2**30:.1f} of {total / 2**30:.1f} GiB in {dt:.0f} s "
          f"({done[0] / max(dt, 1e-9) / 1e6:.0f} MB/s)" + ("" if done[0] >= total else ", timed out, continuing"))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # a preload problem must never fail an evaluation
        print(f"preload: skipped ({e})")
        sys.exit(0)
