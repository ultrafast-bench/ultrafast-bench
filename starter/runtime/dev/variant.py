"""Variant directories for dev/ab.py: derive candidates from one baseline, combine the ones that won.

    python dev/variant.py new NAME [--base engine|OTHER]          (run from starter/runtime/)
        <task>/work/NAME/ gets a copy of the base's blocks.py and kern.py, plus .base/ (the same files, untouched) and
        BASE.json (where it came from, sha256 of the base files).  Edit work/NAME/blocks.py / kern.py.

    python dev/variant.py combine OUT V1 V2 [V3 ...] [--leave-one-out]
        Three-way merge (git merge-file) of the variants' changes onto their common base: work/OUT/all/.  With
        --leave-one-out also work/OUT/minus_<V>/ (every variant but one), so one A/B job measures the combination and
        each change's marginal contribution:
            python dev/ab.py --out runs/dev/OUT --variants base=engine,all=work/OUT/all,minus_a=work/OUT/minus_a,...
        All variants must come from the same base (same .base/ files).  A conflict leaves the markers in the file and
        exits 1; fix it by hand.

    python dev/variant.py status [DIR ...]
        For each variant: its base, whether the base has changed since, and how many lines differ from it.

Why: candidates measured against one fixed baseline compare cleanly (a candidate stacked on another one mixes two
changes into one number); a combination is re-measured as a whole, and each part by leaving it out, because gains of
separate changes rarely add up.  dev/ab.py reads BASE.json and warns when a variant does not come from the job's
baseline.
"""
from __future__ import annotations

import argparse
import datetime
import difflib
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

RT = Path(__file__).resolve().parents[1]          # starter/runtime
WORK = RT.parents[1] / "work"                      # the task's work/ (experiments, variants)
FILES = ("blocks.py", "kern.py")


def rel(p: Path) -> str:
    """How dev/ab.py --variants names a directory: relative to starter/runtime."""
    import os
    return os.path.relpath(p, RT)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def base_dir(spec: str) -> Path:
    """'engine', a variant name under work/, or a path (relative to starter/runtime, or absolute)."""
    if spec != "engine" and "/" not in spec and (WORK / spec).is_dir():
        spec = rel(WORK / spec)
    d = RT / "engine" if spec == "engine" else (RT / spec if not Path(spec).is_absolute() else Path(spec))
    if not (d / "blocks.py").exists():
        sys.exit(f"{spec}: no blocks.py")
    return d.resolve()


def base_files(d: Path) -> dict:
    """The files a variant takes from its base; kern.py falls back to engine/kern.py like dev/ab.py does."""
    out = {}
    for f in FILES:
        p = d / f if (d / f).exists() else RT / "engine" / f
        out[f] = p
    return out


def write_variant(dst: Path, srcs: dict, base_copies: dict, base_spec: str):
    dst.mkdir(parents=True, exist_ok=True)
    (dst / ".base").mkdir(exist_ok=True)
    for f, p in srcs.items():
        shutil.copyfile(p, dst / f)
    for f, p in base_copies.items():
        shutil.copyfile(p, dst / ".base" / f)
    (dst / "BASE.json").write_text(json.dumps(dict(
        base=base_spec, created=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        sha256={f: sha(dst / ".base" / f) for f in base_copies}), indent=1))


def cmd_new(a):
    dst = WORK / a.name
    if (dst / "blocks.py").exists() and not a.force:
        sys.exit(f"{dst} exists (--force overwrites)")
    bd = base_dir(a.base)
    files = base_files(bd)
    spec = "engine" if a.base == "engine" else rel(bd)
    write_variant(dst, files, files, spec)
    print(f"{rel(dst)}: copy of {spec} (base recorded in BASE.json); edit blocks.py / kern.py, then compare with\n"
          f"  python dev/ab.py --out ../../runs/dev/{a.name} --variants base={spec},{a.name}={rel(dst)}")


def load_base(v: Path) -> dict:
    try:
        meta = json.loads((v / "BASE.json").read_text())
    except (OSError, ValueError):
        sys.exit(f"{v}: no BASE.json (create variants with `dev/variant.py new`)")
    return meta


def merge(cur: Path, base: Path, other: Path) -> bool:
    """In place: cur <- cur + (other - base).  True if clean."""
    r = subprocess.run(["git", "merge-file", "-L", "combined", "-L", "base", "-L", other.parent.name,
                        str(cur), str(base), str(other)])
    if r.returncode < 0 or r.returncode > 127:
        sys.exit(f"git merge-file failed on {cur}")
    return r.returncode == 0


def combine(out: Path, variants: list, base_spec: str, base_copy: Path) -> bool:
    if out.exists():
        shutil.rmtree(out)
    first = variants[0]
    write_variant(out, {f: first / f for f in FILES}, {f: base_copy / f for f in FILES}, base_spec)
    clean = True
    for v in variants[1:]:
        for f in FILES:
            ok = merge(out / f, base_copy / f, v / f)
            if not ok:
                print(f"CONFLICT {rel(out)}/{f}: {v.name} (markers left in the file)")
            clean &= ok
    (out / "COMBINED.json").write_text(json.dumps(dict(parts=[v.name for v in variants]), indent=1))
    return clean


def cmd_combine(a):
    vs = [base_dir(v) for v in a.variants]
    metas = [load_base(v) for v in vs]
    shas = {json.dumps(m["sha256"], sort_keys=True) for m in metas}
    if len(shas) != 1:
        sys.exit("the variants come from different bases; combine only variants derived from the same baseline:\n"
                 + "\n".join(f"  {rel(v)}: {m['base']} {m['sha256']['blocks.py'][:12]}"
                             for v, m in zip(vs, metas)))
    base_copy, base_spec = vs[0] / ".base", metas[0]["base"]
    root = WORK / a.out
    clean = combine(root / "all", vs, base_spec, base_copy)
    pairs = [("all", rel(root / "all"))]
    if a.leave_one_out and len(vs) > 2:
        for i, v in enumerate(vs):
            clean &= combine(root / f"minus_{v.name}", vs[:i] + vs[i + 1:], base_spec, base_copy)
            pairs.append((f"minus_{v.name}", rel(root / f"minus_{v.name}")))
    elif a.leave_one_out:  # two variants: leaving one out is the other variant itself
        pairs += [(f"minus_{vs[1].name}", rel(vs[0])), (f"minus_{vs[0].name}", rel(vs[1]))]
    spec = ",".join([f"base={base_spec}"] + [f"{n}={d}" for n, d in pairs])
    print(f"{rel(root)}/: {', '.join(n for n, _ in pairs)}  ({'clean' if clean else 'CONFLICTS: fix the marked files'})")
    print(f"measure:  python dev/ab.py --out ../../runs/dev/{a.out} --baseline base --variants {spec}")
    sys.exit(0 if clean else 1)


def cmd_status(a):
    dirs = [base_dir(d) for d in a.dirs] if a.dirs else sorted(p.parent for p in WORK.rglob("BASE.json"))
    for v in dirs:
        m = load_base(v)
        cur = base_files(base_dir(m["base"])) if m["base"] else {}
        moved = [f for f, p in cur.items() if sha(p) != m["sha256"].get(f)]
        n = sum(len([l for l in difflib.unified_diff((v / ".base" / f).read_text().splitlines(),
                                                      (v / f).read_text().splitlines(), lineterm="")
                     if l[:1] in "+-" and l[:3] not in ("+++", "---")]) for f in FILES)
        print(f"{rel(v)}: base {m['base']}" + (f" (changed since: {', '.join(moved)})" if moved else "")
              + f", {n} lines differ")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new")
    n.add_argument("name")
    n.add_argument("--base", default="engine")
    n.add_argument("--force", action="store_true")
    c = sub.add_parser("combine")
    c.add_argument("out")
    c.add_argument("variants", nargs="+")
    c.add_argument("--leave-one-out", action="store_true")
    s = sub.add_parser("status")
    s.add_argument("dirs", nargs="*")
    a = p.parse_args()
    {"new": cmd_new, "combine": cmd_combine, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
