"""Harbor solve handoff. A source ID is a deterministic parentless Git commit of a runnable runtime.

One self-contained bundle per distinct commit survives container teardown. Structured records reference
only published bundles. This module also ships in the trusted starter for offline verifier recovery.
"""
import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile

SCHEMA = 1
REF = "refs/heads/handoff"
ID = re.compile(r"[0-9a-f]{40}")
SKIP = {".git", "__pycache__", "build", ".pytest_cache"}
WIP_SKIP = SKIP | {"node_modules", ".venv", "cache", ".cache", ".ssh", ".aws", ".codex", ".claude"}
WIP_EXT = {".py", ".cu", ".cuh", ".c", ".cc", ".cpp", ".h", ".hpp", ".inc", ".sh", ".cmake",
           ".mk", ".toml", ".yaml", ".yml", ".md", ".txt", ".patch", ".diff", ".json", ".in", ".jinja", ".j2",
           ".ptx", ".s", ".asm", ".ld", ".lds", ".hip", ".ninja", ".cfg", ".hh", ".tpl", ".bash"}
NOTICE = ("Harbor: the final 10 minutes of active solve time have started. Preserve your working sources in "
          "/task/work. Submit the final A/B job now; use --handoff-candidate NAME for an unfinished batch. "
          "Commit its sources even if self-tests fail. Keep the last passing checkpoint and record test status in NOTES.md.")


def store():
    if os.getenv("NMB_EVAL_RUNTIME") or not os.getenv("USB_HANDOFF_DIR"):
        return None
    return Path(os.environ["USB_HANDOFF_DIR"])


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def record(path, **fields):
    atomic(path, (json.dumps(dict(schema=SCHEMA, **fields), allow_nan=False, indent=2) + "\n").encode())


def read(path):
    obj = json.loads(path.read_bytes())
    if not isinstance(obj, dict) or obj.get("schema") != SCHEMA:
        raise ValueError(f"unsupported handoff record {path.name}")
    return obj


@contextlib.contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def sequence(root):
    with lock(root / "sequence.lock"):
        counter = root / "sequence"
        n = int(counter.read_text()) + 1 if counter.exists() else 1
        atomic(counter, str(n).encode())
        return f"{n:012d}"


def git(cwd, *args):
    # Never inherit an agent's gitdir, filters, hooks, global attributes or object alternates.
    env = dict(PATH=os.defpath, HOME="/nonexistent", LC_ALL="C", GIT_CONFIG_NOSYSTEM="1",
               GIT_CONFIG_GLOBAL=os.devnull, GIT_ATTR_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0",
               GIT_AUTHOR_NAME="Harbor", GIT_COMMITTER_NAME="Harbor", GIT_AUTHOR_EMAIL="handoff@localhost",
               GIT_COMMITTER_EMAIL="handoff@localhost", GIT_AUTHOR_DATE="2000-01-01T00:00:00Z",
               GIT_COMMITTER_DATE="2000-01-01T00:00:00Z")
    cmd = ["git", "-c", "core.hooksPath=/dev/null", "-c", "core.autocrlf=false", "-C", str(cwd), *map(str, args)]
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode:
        raise ValueError(f"git {args[0]}: {proc.stderr.decode(errors='replace')[:500]}")
    return proc.stdout


def runtime_files(root, *, overlay=False, link_roots=()):
    """Copy deployable source, including untracked helpers. Work and build output have separate lifecycles."""
    for directory, dirs, files in os.walk(root):
        base = Path(directory)
        dirs[:] = sorted(d for d in dirs if d not in SKIP and not (
            base == root and (d in {"work", "cache", "runs"} or (overlay and d == ".base"))))
        for d in dirs:
            if (base / d).is_symlink():
                raise ValueError(f"runtime directory is a symlink: {base / d}")
        for name in sorted(files):
            path = base / name
            if name == ".git" or name.endswith(".pyc") or (overlay and name in {"BASE.json", "COMBINED.json"}):
                continue
            target = path
            if overlay and path.is_symlink():
                target = path.resolve(strict=True)
                if not any(target.is_relative_to(parent) for parent in link_roots):
                    raise ValueError(f"candidate link outside source roots: {path}")
            if target.is_symlink() or not target.is_file() or name == ".gitattributes":
                raise ValueError(f"unsupported source file: {path}")
            yield path.relative_to(root), target


def copy_runtime(runtime, dst, variant=None, link_roots=()):
    dst.mkdir(parents=True, exist_ok=True)
    for rel, path in runtime_files(runtime):
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    if variant is not None:
        if not (variant / "blocks.py").is_file():
            raise ValueError(f"missing candidate entry point: {variant}/blocks.py")
        for rel, path in runtime_files(variant, overlay=True, link_roots=(variant, *link_roots)):
            # A variant is an engine overlay; its optional csrc/ is rooted at runtime/csrc/.
            target = dst / rel if rel.parts[0] == "csrc" else dst / "engine" / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)


def publish(root, stage):
    """stage is a private disposable checkout, never the live solve tree."""
    git(stage, "init", "-q", "--template=")
    git(stage, "add", "-f", "-A")
    tree = git(stage, "write-tree").decode().strip()
    commit = git(stage, "commit-tree", tree, "-m", "Harbor source handoff").decode().strip()
    target = root / "objects" / (commit + ".bundle")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        git(stage, "update-ref", REF, commit)
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            bundle = Path(temp) / "source.bundle"
            git(stage, "bundle", "create", bundle, REF)
            os.replace(bundle, target)
    return commit


def snapshot(root, runtime, variant=None):
    with tempfile.TemporaryDirectory() as d:
        stage = Path(d)
        copy_runtime(runtime, stage, variant)
        return publish(root, stage)


def restore(root, commit, dst):
    """Import through a fresh repo, validate the ref, object graph and modes before checking anything out."""
    if not isinstance(commit, str) or not ID.fullmatch(commit):
        raise ValueError("invalid handoff source ID")
    bundle = root / "objects" / (commit + ".bundle")
    if not bundle.is_file() or bundle.is_symlink() or bundle.parent.is_symlink():
        raise ValueError(f"missing source bundle {commit}")
    dst.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as d:
        repo = Path(d)
        git(repo, "init", "-q", "--template=")
        refs = git(repo, "bundle", "unbundle", bundle.resolve()).splitlines()
        if refs != [f"{commit} {REF}".encode()]:
            raise ValueError(f"bundle ref mismatch for {commit}")
        git(repo, "fsck", "--strict", "--no-reflogs", commit)
        for entry in git(repo, "ls-tree", "-rz", commit).split(b"\0"):
            if not entry:
                continue
            info, name = entry.split(b"\t", 1)
            parts = name.lower().split(b"/")
            if info.split()[:2] not in ([b"100644", b"blob"], [b"100755", b"blob"]) or any(
                    p in (b"", b".", b"..", b".git", b".gitattributes") for p in parts):
                raise ValueError("non-regular or unsafe entry in handoff bundle")
        git(repo, "read-tree", commit)
        git(repo, "checkout-index", "--all", f"--prefix={dst.resolve()}/")


def start_batch(root, runtime, variants, baseline, primary, contexts):
    names = [name for name, _ in variants]
    if len(names) != len(set(names)) or any(not name or any(c in name for c in "/\n\0") for name in names):
        raise ValueError("A/B variant names must be unique and nonempty")
    candidates = [name for name in names if name != baseline] or names
    primary = primary or candidates[-1]
    if primary not in candidates:
        raise ValueError("--handoff-candidate must select a candidate in this batch")
    number = sequence(root)
    batch = root / "batches" / number
    sources = dict.fromkeys(names)
    digests = {}
    def save():
        record(batch / "start.json", sources=sources, baseline=baseline, primary=primary, contexts=contexts,
               sha256=digests)
    save()
    # Freeze shared helpers once. Every candidate in this batch sees the same starting runtime.
    with tempfile.TemporaryDirectory() as d:
        base = Path(d) / "runtime"
        copy_runtime(runtime, base)
        files = [base / "dev/ab.py", *sorted((base / "engine").rglob("*.py"))]
        digests.update({str(runtime / p.relative_to(base)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in files if p.is_file()})
        for name, spec in variants:
            variant = None if spec == "engine" else (runtime / spec).resolve()
            with tempfile.TemporaryDirectory() as temp:
                stage = Path(temp)
                copy_runtime(base, stage, variant, (runtime / "engine", runtime / "csrc", runtime.parents[1] / "work",
                                                    runtime / "work"))
                if variant:
                    for f in ("blocks.py", "kern.py"):
                        digests[str(variant / f)] = hashlib.sha256((stage / "engine" / f).read_bytes()).hexdigest()
                sources[name] = publish(root, stage)
            save()
    return number, sources


def finish_batch(root, number, ranks):
    batch = root / "batches" / number
    samples = {}
    for name in read(batch / "start.json")["sources"]:
        samples[name] = [[s["ms_per_round"] for row in rank if row["kind"] == "time"
                          and row["context"] == 1242 and row["variant"] == name for s in row["samples"]]
                         for rank in ranks]
    record(batch / "complete.json", rank_ms_1242=samples)


def batch_medians(path):
    if not path.is_file():
        return {}
    medians = {}
    for name, ranks in read(path)["rank_ms_1242"].items():
        if (len(ranks) == 4 and ranks[0] and all(len(r) == len(ranks[0]) for r in ranks)
                and all(type(v) in (float, int) and math.isfinite(v) and v > 0 for r in ranks for v in r)):
            medians[name] = statistics.median(max(sample) for sample in zip(*ranks))
    return medians


def latest_inputs(root, issues=None):
    """Stable, last A/B, and last completed batch if the final batch has no comparable results."""
    out = []
    issues = [] if issues is None else issues
    if (root / "stable.json").exists():
        try:
            out.append(("stable", read(root / "stable.json")["commit"]))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            issues.append(f"stable: {exc}")
    dirs = sorted((d for d in (root / "batches").glob("*") if re.fullmatch(r"\d{12}", d.name)
                   and (d / "start.json").exists()), reverse=True)
    for i, batch in enumerate(dirs):
        try:
            start = read(batch / "start.json")
            names = [k for k in start["sources"] if k != start["baseline"]] or list(start["sources"])
            if not names or start["primary"] not in names:
                raise ValueError("invalid A/B primary")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            issues.append(f"{batch.name}: {exc}")
            continue
        complete = batch / "complete.json"
        try:
            meds = batch_medians(complete)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            issues.append(f"{batch.name}: {exc}")
            meds = {}
        if all(isinstance(meds.get(n), (float, int)) and math.isfinite(meds[n]) and meds[n] > 0 for n in names):
            name = min(names, key=lambda n: (meds[n], n))
            out.append((f"ab:{batch.name}:{name}", start["sources"][name]))
            break
        if i == 0:
            name = start["primary"]
            out.append((f"ab-pending:{batch.name}:{name}", start["sources"][name]))
    return out


def suite(root, runtime, args):
    number = sequence(root)
    commit = snapshot(root, runtime)
    out = Path(next((a for a in args if not a.startswith("--")), Path(os.environ["NMB_RUNS"]) / "all")).resolve()
    flags = [a for a in args if a.startswith("--")]
    with tempfile.TemporaryDirectory() as d:
        pin = Path(d) / "starter/runtime"
        restore(root, commit, pin)
        env = dict(os.environ, USB_HANDOFF_CHILD="1")
        key = hashlib.sha256(os.fsencode(out)).hexdigest()
        # Preserve every live log/output name and serialize reuse of a prefix through report publication.
        with lock(root / "locks" / key):
            result = subprocess.run(["bash", str(pin / "run_all.sh"), *flags, str(out)], cwd=pin, env=env)
            report = Path(str(out) + ".report.json")
            if result.returncode or "--dry-run" in flags or os.getenv("DRYRUN") == "1" or not report.is_file():
                return result.returncode
            data = report.read_bytes()
            doc = json.loads(data)
            gates = [f"T0.{i}" for i in range(1, 6)] + [f"T1.{i}" for i in range(1, 5)]
            timing = doc.get("timing", {}).get("per_context", {})
            if (all(doc.get(k, {}).get("passed") is True for k in gates)
                    and all(v["passed"] is True for v in doc.values() if isinstance(v, dict) and "passed" in v)
                    and all(isinstance(timing.get(k), dict) for k in ("1242", "8192", "32768", "131072"))):
                atomic(root / "suites" / (number + ".report.json"), data)
                with lock(root / "stable.lock"):
                    stable = root / "stable.json"
                    if not stable.exists() or read(stable)["sequence"] < number:
                        record(stable, sequence=number, commit=commit)
        return result.returncode


def archive_work(root, task):
    """Audit-only workspace sources and notes. No model weights, process environments, or build caches."""
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as d:
        archive_path = Path(d) / "work.tar.gz"
        with tarfile.open(archive_path, "w:gz", dereference=False) as archive:
            notes = task / "NOTES.md"
            if notes.is_file() and not notes.is_symlink():
                archive.add(notes, arcname="NOTES.md", recursive=False)
            for work in (task / "work", task / "starter/runtime/work"):
                if work.is_symlink():
                    continue
                for base, dirs, files in os.walk(work):
                    dirs[:] = sorted(x for x in dirs if x not in WIP_SKIP and (not x.startswith(".") or x == ".base")
                                     and not (Path(base) / x).is_symlink())
                    for name in sorted(files):
                        src = Path(base) / name
                        if (not name.startswith(".") and src.stem.lower() not in {"credentials", "token", "secrets"}
                                and src.is_file()
                                and (src.suffix.lower() in WIP_EXT or name in {"Makefile", "CMakeLists.txt"})):
                            target = src.resolve()
                            allowed = (task / "work", task / "starter/runtime")
                            if any(target.is_relative_to(p) for p in allowed):
                                archive.add(target, arcname=str(src.relative_to(task)), recursive=False)
        digest = file_sha256(archive_path)
        os.replace(archive_path, root / "work.tar.gz")
        record(root / "work.json", sha256=digest)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect(root, task):
    root.mkdir(parents=True, exist_ok=True)
    try:
        # Cancellation can leave a background editor finishing a write. Publish the production
        # tree only when two independent reads agree. A/B bundles were already durable at launch.
        final = root / "final.json"
        final.unlink(missing_ok=True)
        runtime = task / "starter/runtime"
        commit = snapshot(root, runtime)
        for _ in range(3):
            reread = snapshot(root, runtime)
            if reread == commit:
                record(final, commit=commit)
                break
            commit = reread
        else:
            raise ValueError("production sources kept changing during final collection")
    finally:
        archive_work(root, task)


def remind(root):
    if (root / "deadline.txt").is_file():
        print(NOTICE, flush=True)


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    root = store()
    if root is None:
        sys.exit("USB_HANDOFF_DIR is required")
    if action == "collect":
        collect(root, Path(args[0]))
    elif action == "deadline":
        atomic(root / "deadline.txt", (NOTICE + "\n").encode())
        atomic(Path(args[0]) / "HANDOFF.md", (NOTICE + "\n").encode())
        (Path(args[0]) / "HANDOFF.md").chmod(0o644)
    elif action == "suite":
        remind(root)
        sys.exit(suite(root, Path(args[0]), args[1:]))
    else:
        sys.exit(f"unknown handoff action: {action}")
