"""The environment's read-only FlashInfer artifact store (FLASHINFER_CUBIN_DIR): download once, check before use.

FlashInfer fetches prebuilt kernels (trtllm-gen FMHA / GEMM / batched GEMM, DeepGEMM, CuTe-DSL FMHA) from NVIDIA's
artifactory on first use.  The evaluator rebuilds in clean caches, so without a store every verification depends on
the network; run6 / run7 (2026-11-24) were verified without a proxy and both failed there (reward 0, not a score).
Agents and the evaluator therefore read one store that the environment provides, like the checkpoint.

    $NMB_PY cubin_store.py download DIR   # once, by the environment owner, with network; writes DIR.partial, then DIR
    $NMB_PY cubin_store.py check [DIR]    # DIR defaults to $FLASHINFER_CUBIN_DIR; exit 0 = complete, 2 = not

Trust anchor: the manifest hashes pinned in the installed FlashInfer (flashinfer.artifacts.CheckSumHash).  `check`
verifies each manifest against its pin and every file the manifests list for this host against its sha256, so a store
that is incomplete or altered is refused before any GPU work.  Run it with the task's Python (NMB_PY).
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


def _pins():
    from flashinfer import __version__
    from flashinfer.artifacts import ArtifactPath, CheckSumHash
    cpu = "aarch64" if platform.machine() in ("aarch64", "arm64") else "x86_64"
    dirs = [ArtifactPath.TRTLLM_GEN_FMHA, ArtifactPath.TRTLLM_GEN_BMM, ArtifactPath.TRTLLM_GEN_GEMM,
            ArtifactPath.DEEPGEMM] + [f"{ArtifactPath.DSL_FMHA}{cpu}/{arch}/" for arch in ArtifactPath.DSL_FMHA_ARCHS]
    return __version__, {d: CheckSumHash.map_checksums[d + "checksums.txt"] for d in dirs}


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def check(store: Path, workers: int = 1) -> dict:
    if not 1 <= workers <= 32:
        raise ValueError('cubin check workers must be between 1 and 32')
    version, pins = _pins()
    out = dict(store=str(store), flashinfer=version, manifests=len(pins), files=0, bytes=0, problems=[])
    if not store.is_dir():
        out["problems"].append("store directory missing")
        return out
    for d, pin in pins.items():
        manifest = store / d / "checksums.txt"
        if not manifest.is_file():
            out["problems"].append(f"missing manifest {d}checksums.txt")
            continue
        if _sha(manifest) != pin:
            out["problems"].append(f"manifest {d}checksums.txt does not match the pin in flashinfer.artifacts")
            continue
        def check_file(line):
            sha, name = line.split()
            f = store / d / name
            if not f.is_file():
                return 0, f"missing {d}{name}"
            if _sha(f) != sha:
                return 0, f"checksum mismatch {d}{name}"
            return f.stat().st_size, None

        lines = [line for line in manifest.read_text().splitlines() if line.strip()]
        # Ordered map preserves the original diagnostic order and all hash checks.
        # Parallel reads avoid tens of thousands of serial network-filesystem round trips.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for size, problem in pool.map(check_file, lines):
                if problem:
                    out["problems"].append(problem)
                else:
                    out["files"] += 1
                    out["bytes"] += size
    out["ok"] = not out["problems"]
    out["problems"] = out["problems"][:50]
    return out


def download(store: Path) -> None:
    """Every file the pinned manifests list.  flashinfer.artifacts.download_artifacts() fetches only .cubin / .h and
    leaves the CuTe-DSL FMHA libraries (.so, 1456 files in 0.6.18) to on-demand download, so it is not used.
    Resumable: files already in DIR.partial are kept (check() verifies every checksum at the end)."""
    if store.exists():
        sys.exit(f"{store} exists; the store is immutable (make a new one for another FlashInfer version)")
    tmp = store.with_name(store.name + ".partial")
    tmp.mkdir(parents=True, exist_ok=True)
    os.environ["FLASHINFER_CUBIN_DIR"] = str(tmp)  # read when flashinfer.jit.env is imported
    from concurrent.futures import ThreadPoolExecutor
    import requests
    from flashinfer.jit.cubin_loader import FLASHINFER_CUBINS_REPOSITORY, download_file, safe_urljoin
    _, pins = _pins()
    session = requests.Session()

    def fetch(rel: str) -> bool:
        dest = tmp / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        return dest.is_file() or download_file(safe_urljoin(FLASHINFER_CUBINS_REPOSITORY, rel), str(dest), session=session)

    if not all(fetch(d + "checksums.txt") for d in pins):
        sys.exit("could not fetch the pinned manifests")
    names = [d + line.split()[1] for d in pins for line in (tmp / d / "checksums.txt").read_text().splitlines()
             if line.strip()]
    with ThreadPoolExecutor(int(os.environ.get("FLASHINFER_CUBIN_DOWNLOAD_THREADS", "8"))) as pool:
        failed = [n for n, ok in zip(names, pool.map(fetch, names)) if not ok]
    if failed:
        sys.exit(f"{len(failed)} downloads failed, first {failed[:5]}; rerun to resume")
    for lock in tmp.rglob("*.lock"):  # FlashInfer's download locks; loading from a complete store takes none
        lock.unlink()
    res = check(tmp)
    if not res["ok"]:
        sys.exit(json.dumps(res, indent=1))
    for p in sorted(tmp.rglob("*"), reverse=True):  # read-only for everyone
        p.chmod(0o555 if p.is_dir() else 0o444)
    tmp.chmod(0o555)
    tmp.rename(store)
    print(json.dumps(dict(res, store=str(store)), indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "download":
        download(Path(sys.argv[2]).resolve())
    elif cmd == "check":
        arg = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("FLASHINFER_CUBIN_DIR", "")
        if not arg:
            print(json.dumps(dict(ok=False, problems=["FLASHINFER_CUBIN_DIR is not set"])))
            sys.exit(2)
        r = check(Path(arg).resolve(), workers=int(os.environ.get('FLASHINFER_CUBIN_CHECK_THREADS', '1')))
        print(json.dumps(r, indent=1))
        sys.exit(0 if r["ok"] else 2)
    else:
        sys.exit(__doc__)
