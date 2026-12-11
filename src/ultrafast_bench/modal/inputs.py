"""Export and import a proven TP4 processed cache without changing the frozen engine.

Run export in the pinned CPU-only runtime image. A source cache must match the
engine's original key before export. Import verifies that provenance and the
transported bytes, then indexes the same tensors for the relocated metadata.
The raw checkpoint is deliberately absent; this artifact supports cache hits only.
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import time


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def samples(path):
    size = Path(path).stat().st_size
    out = []
    with Path(path).open("rb") as f:
        for offset in sorted({0, max(0, size // 2 - (1 << 19)), max(0, size - (1 << 20))}):
            f.seek(offset)
            data = f.read(1 << 20)
            out.append(dict(offset=offset, size=len(data), sha256=hashlib.sha256(data).hexdigest()))
    return out


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def runtime_identity(runtime):
    sys.path.insert(0, str(Path(runtime).resolve()))
    from engine import weights
    import torch
    import flashinfer
    return weights, dict(
        torch=torch.__version__, flashinfer=flashinfer.__version__,
        source_sha256={n: digest(Path(runtime) / "engine" / n) for n in ("weights.py", "ckpt.py")},
    )


def export(args):
    root, ckpt = Path(args.root), Path(args.checkpoint)
    weights, identity = runtime_identity(args.runtime)
    if (root / "manifest.json").exists():
        raise RuntimeError("Refusing to replace an existing manifest")
    entries = {p.name: dict(size=p.stat().st_size, mtime=int(p.stat().st_mtime))
               for p in sorted(ckpt.iterdir())}
    proof = json.loads(Path(args.source_proof).read_text()) if args.source_proof else None
    if proof and (proof.get("schema") != 1 or not proof.get("passed") or
                  proof.get("method") != "full-tensor-byte-comparison" or len(proof["ranks"]) != 4):
        raise RuntimeError("Invalid source tensor comparison certificate")
    records = []
    for rank in range(4):
        key = weights._cache_key(str(ckpt), rank, 4, None)
        source_key = key
        if proof:
            pr = proof["ranks"][rank]
            if not (pr["passed"] and pr["rank"] == rank and pr["runtime"] == identity and
                    pr["source_key"] == key and pr["source_checkpoint_entries"] == entries):
                raise RuntimeError(f"Tensor proof does not cover current rank {rank}/runtime/checkpoint")
            source_key = pr["cache_key"]
        path = root / "weights" / source_key / f"rank{rank}.pt"
        if not path.is_file():
            raise RuntimeError(f"Source cache miss: {path}")
        before = path.stat()
        print(f"Hashing rank {rank}: {before.st_size} bytes, validated source key {key}", flush=True)
        rec = dict(rank=rank, source_key=source_key, checkpoint_key=key,
                   path=str(path.relative_to(root)), size=before.st_size,
                   sha256=digest(path), samples=samples(path))
        if proof and (rec["sha256"] != pr["sha256"] or rec["size"] != pr["size"]):
            raise RuntimeError(f"Shard bytes differ from the proven cache: {path}")
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"Source changed while hashing: {path}")
        records.append(rec)
        print(f"Rank {rank} SHA-256 {rec['sha256']}", flush=True)
    # Freeze exactly the public inputs required by context 1242, tf=0.
    archive = root / "support.tar.gz"
    print("Packing tokenizer/config, public prefill/autotune, and FlashInfer cubins", flush=True)
    with tarfile.open(archive, "w:gz", compresslevel=1, dereference=True) as tar:
        for path in sorted(ckpt.iterdir()):
            if path.suffix != ".safetensors":
                tar.add(path, arcname="ckpt/" + path.name)
        ref = Path(args.reference)
        for name in ["ref_1242_L300.json", "autotune"] + [
            f"dump_1242_L300/prefill_state_rank{r}.pt" for r in range(4)
        ]:
            tar.add(ref / name, arcname="reference_data/" + name)
        tar.add(args.cubins, arcname="flashinfer_cubins")
    # Original key must still identify every source shard after the export.
    for rec in records:
        if weights._cache_key(str(ckpt), rec["rank"], 4, None) != rec["checkpoint_key"]:
            raise RuntimeError("Checkpoint identity changed during export")
    manifest = dict(
        schema=1, kind="processed-cache-only", created_at=time.time(), world=4, n_layers=None,
        runtime=identity, source_checkpoint_entries=entries, weights=records,
        support=dict(path=archive.name, size=archive.stat().st_size, sha256=digest(archive)),
        provenance=args.provenance, source_tensor_proof=proof,
    )
    write_json(root / "manifest.json", manifest)
    print(f"EXPORT_OK manifest_sha256={digest(root / 'manifest.json')}", flush=True)


def read_manifest(root, expected, runtime):
    root = Path(root)
    if digest(root / "manifest.json") != expected:
        raise RuntimeError("Manifest digest does not match the pinned export")
    manifest = json.loads((root / "manifest.json").read_text())
    weights, identity = runtime_identity(runtime)
    if manifest["schema"] != 1 or manifest["kind"] != "processed-cache-only":
        raise RuntimeError("Unsupported processed cache artifact")
    if manifest["runtime"] != identity or manifest["world"] != 4 or manifest["n_layers"] is not None:
        raise RuntimeError("Runtime or TP layout differs from the source cache")
    if [r["rank"] for r in manifest["weights"]] != list(range(4)):
        raise RuntimeError("Expected exactly four source ranks")
    for rec in manifest["weights"]:
        relative = f"weights/{rec['source_key']}/rank{rec['rank']}.pt"
        if rec["path"] != relative or len(rec["source_key"]) != 20:
            raise RuntimeError("Invalid source shard path")
        path = root / relative
        if path.stat().st_size != rec["size"] or samples(path) != rec["samples"]:
            raise RuntimeError(f"Shard size/sample mismatch: {relative}")
    return manifest, weights


def verify(args):
    """CPU staging: full cloud hashes precede a durable, digest-bound READY marker."""
    root = Path(args.root)
    manifest, _ = read_manifest(root, args.manifest_sha256, args.runtime)
    started = time.monotonic()
    for rec in manifest["weights"]:
        print(f"Verifying {rec['path']} ({rec['size']} bytes)", flush=True)
        if digest(root / rec["path"]) != rec["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch: {rec['path']}")
    weight_seconds = time.monotonic() - started
    rec = manifest["support"]
    if digest(root / rec["path"]) != rec["sha256"]:
        raise RuntimeError("Support archive SHA-256 mismatch")
    # New versioned Volume only. Never overwrite an existing extracted tree.
    support = root / "support"
    if support.exists():
        raise RuntimeError("Support tree already exists; inspect the previous staging result")
    temp = root / "support.extracting"
    temp.mkdir(exist_ok=False)
    with tarfile.open(root / manifest["support"]["path"]) as tar:
        tar.extractall(temp, filter="data")
    temp.rename(support)
    write_json(root / "VERIFIED.json", dict(manifest_sha256=args.manifest_sha256, verified_at=time.time(),
                                          weights=[r["sha256"] for r in manifest["weights"]],
                                          weights_read_seconds=weight_seconds,
                                          weights_bytes=sum(r["size"] for r in manifest["weights"]),
                                          total_seconds=time.monotonic() - started))
    print("FULL_VERIFY_OK", flush=True)


def prepare(args):
    root = Path(args.root)
    probe = root / f".readonly-probe-{os.getpid()}"
    try:
        with probe.open("x"):
            pass
    except OSError as exc:
        if exc.errno not in (errno.EROFS, errno.EACCES, errno.EPERM):
            raise
    else:
        probe.unlink()
        raise RuntimeError("Input mount is writable; expected a read-only Volume/bind mount")
    manifest, weights = read_manifest(root, args.manifest_sha256, args.runtime)
    marker = json.loads((root / "VERIFIED.json").read_text())
    if marker["manifest_sha256"] != args.manifest_sha256 or marker["weights"] != [
        r["sha256"] for r in manifest["weights"]
    ]:
        raise RuntimeError("Full verification marker does not match this artifact")
    aliases = Path(args.alias_root)
    aliases.mkdir(parents=True, exist_ok=True)
    data = aliases.parent
    for name in ("ckpt", "reference_data", "flashinfer_cubins"):
        target = root / "support" / name
        link = data / name
        if not target.is_dir():
            raise RuntimeError(f"Missing support input: {target}")
        if link.is_symlink() and link.resolve() == target.resolve():
            continue
        link.symlink_to(target, target_is_directory=True)
    index = json.loads((data / "ckpt" / "model.safetensors.index.json").read_text())["weight_map"]
    if any((data / "ckpt" / name).exists() for name in set(index.values())):
        raise RuntimeError("Processed-only artifact unexpectedly contains raw fallback shards")
    mapping = []
    for rec in manifest["weights"]:
        key = weights._cache_key(str(data / "ckpt"), rec["rank"], 4, None)
        path = aliases / key / f"rank{rec['rank']}.pt"
        path.parent.mkdir(exist_ok=True)
        source = (root / rec["path"]).resolve()
        if not path.exists():
            path.symlink_to(source)
        if path.resolve() != source or path.stat().st_size != rec["size"]:
            raise RuntimeError(f"Invalid cache import: {path}")
        mapping.append(dict(rank=rec["rank"], source_key=rec["source_key"], imported_key=key,
                            sha256=rec["sha256"], path=str(path)))
    for rank in range(4):
        if not (data / "reference_data" / "dump_1242_L300" / f"prefill_state_rank{rank}.pt").is_file():
            raise RuntimeError(f"Missing rank {rank} prefill")
    report = dict(manifest_sha256=args.manifest_sha256, runtime=manifest["runtime"], cache_imports=mapping,
                  cache_only=True, raw_fallback_shards=0, prepared_at=time.time(), verification=marker)
    if args.report:
        write_json(args.report, report)
    print(json.dumps(report), flush=True)
    print("INPUT_PREFLIGHT_OK", flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["export", "verify", "prepare"])
    p.add_argument("--root", required=True)
    p.add_argument("--runtime", default="/task/starter/runtime")
    p.add_argument("--manifest-sha256")
    p.add_argument("--alias-root", default="/data/weights_cache")
    p.add_argument("--report")
    p.add_argument("--checkpoint")
    p.add_argument("--reference")
    p.add_argument("--cubins")
    p.add_argument("--provenance")
    p.add_argument("--source-proof", help="Full GPU tensor comparison certificate for a legacy source key")
    args = p.parse_args()
    if args.mode != "export" and not args.manifest_sha256:
        p.error("--manifest-sha256 is required")
    {"export": export, "verify": verify, "prepare": prepare}[args.mode](args)


if __name__ == "__main__":
    main()
