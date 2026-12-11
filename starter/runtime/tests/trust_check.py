"""Trust checks shared by the agent's local run (T0.4, T0.5) and the verifier (which runs this file from its trusted copy).

Rules are public; changing this copy has no effect on grading.  Checks:
  binary scan       no prebuilt / opaque files in the runtime tree (build/ and caches excluded)
  static rules      the editable Python sources contain no network, subprocess, pickle / torch.load, dynamic
                    eval / exec / import, sys.modules edits or assignments into frozen runtime modules
  R1                frozen runtime modules are not replaced or monkeypatched after the block code is imported
  R3                device memory outside the captured graph's pool is accounted for by the runtime state, the
                    weights, prepare_weights outputs (S.prep) and declared workspace (S.ws); the unaccounted
                    residual is reported and compared with tests/trust_limits.json (report-only while uncalibrated)
  R5                every executable file mapping comes from the Python environment, CUDA / system libraries or this
                    runtime's own build output

  python tests/trust_check.py cpu [RUNTIME_DIR]     binary scan + static rules (no GPU; also part of --dry-run)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent
# The verifier imports this file from its trusted copy and builds in a separate runtime.
EVAL_RUNTIME = Path(os.environ.get("NMB_EVAL_RUNTIME", RUNTIME)).resolve()

# ----------------------------------------------------------------------------------------------- binary scan (B.2)
BIN_EXT = {".so", ".cubin", ".fatbin", ".ptx", ".o", ".a", ".bin", ".pt", ".pth", ".npy", ".npz", ".safetensors",
           ".pkl", ".pickle", ".whl", ".egg", ".zip", ".tar", ".gz", ".xz", ".zst"}
MAGIC = {b"\x7fELF": "ELF", b"\xb1\x43\x62\x46": "fatbin", b"\x50\xed\x55\xba": "fatbin-wrapper", b"PK\x03\x04": "zip"}
SKIP_DIRS = {"build", "__pycache__", ".git"}          # build/ and caches are dropped by evaluate.py before rebuilding
BLOB_RE = re.compile(rb"[A-Za-z0-9+/=]{8192,}")       # long base64 run inside a text file (embedded binary)
OPAQUE_MIN = 64 << 10                                 # non-text file larger than this is an opaque blob


def scan(root: Path) -> dict:
    findings = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts) or not p.is_file():
            continue
        if p.is_symlink():
            findings.append(dict(path=str(rel), why="symlink"))
            continue
        head = p.open("rb").read(4)
        data = None
        if p.suffix.lower() in BIN_EXT:
            findings.append(dict(path=str(rel), why=f"binary extension {p.suffix}"))
        elif head in MAGIC:
            findings.append(dict(path=str(rel), why=f"{MAGIC[head]} magic"))
        else:
            data = p.read_bytes()
            try:
                data.decode("utf-8")
                text = True
            except UnicodeDecodeError:
                text = False
            if not text and len(data) >= OPAQUE_MIN:
                findings.append(dict(path=str(rel), why=f"opaque non-text file ({len(data)} bytes)"))
            elif text and BLOB_RE.search(data):
                findings.append(dict(path=str(rel), why="embedded base64-like blob (>= 8 KB)"))
    return dict(ok=not findings, findings=findings)



# ------------------------------------------------------------------------------------------------- static rules
# Parsed (AST), not matched line by line: comments, string-built attribute names and aliases do not hide a use.
# What is ruled out is reaching or changing the evaluator, not ordinary Python: block code may build its own CUDA
# extensions (os, pathlib, hashlib, open, __file__), read the runtime's constants and registries, and query graph
# capture (extra streams only while capturing, BLOCKS.md).  It may not import the evaluator (tests/, the server /
# engine / run modules), reach the interpreter's internals (importlib, gc, inspect, ctypes, sys.modules, frames),
# write into any imported module, spawn processes, write the teacher-forcing records, time or measure memory from
# inside a round (that is how it could tell a sampled round from another).  Computing differently under capture
# is not detectable statically: T1.4 checks the timed graph's output, the private review reads the code.
EVALUATOR_MODULES = {"trust_check", "block_gate", "fp32ref", "fp32ref_ka", "fp32ref_km", "fp32ref_draft",
                     "starter_blocks", "snapshots", "e2e", "report", "compare_lp", "calibrate", "checks",
                     "server_mem", "client", "test_trust_check", "test_tolerance_checks", "__main__", "__mp_main__"}
# Imports are an allowlist: the kernel libraries, numerics, and what building a CUDA extension needs (paths, the build
# environment, a content hash).  Checked against the 13 legitimate history submissions (2026-11-27): all of their
# imports are on it.  Everything else (sys, time, datetime, traceback, operator, threading, importlib, ...) is out.
IMPORT_ALLOW = ("torch", "triton", "flashinfer", "sgl_kernel", "deep_gemm", "sglang.kernels", "cutlass", "cuda",
                "numpy", "math", "cmath", "functools", "itertools", "typing", "dataclasses", "collections", "enum",
                "__future__", "os", "pathlib", "hashlib", "contextlib", "re", "struct", "json", "warnings", "abc",
                "copy", "numbers")
OS_ALLOW = {"path", "environ", "makedirs", "getpid", "sep", "cpu_count", "getenv", "fspath", "PathLike", "replace",
            "rename", "remove", "unlink", "listdir", "mkdir"}  # os.* block code may use (no clocks, no processes)
EVALUATOR_RUNTIME = {"server", "engine", "run", "blocks"}  # relative imports block code may not make
BANNED_BUILTINS = {"eval", "exec", "compile", "__import__", "setattr", "delattr", "globals", "vars", "locals",
                   "breakpoint", "memoryview"}
BANNED_ATTRS = {
    # interpreter modules reachable as attributes of allowed ones (torch.sys, os.sys, ...)
    "sys", "builtins", "importlib", "inspect", "traceback", "gc", "ctypes", "operator", "threading", "datetime",
    # interpreter internals / frames
    "modules", "tb_frame", "gi_frame", "cr_frame", "f_code", "_getframe", "f_back", "f_globals", "f_locals", "settrace", "setprofile", "meta_path", "path_hooks",
    "__globals__", "__dict__", "__class__", "__bases__", "__mro__", "__subclasses__", "__code__", "__closure__",
    "__builtins__", "__loader__", "__spec__", "__wrapped__", "__self__", "__func__", "__getattribute__",
    "__setattr__", "__delattr__", "__reduce__", "__reduce_ex__", "__init_subclass__", "__import__",
    # process control
    "system", "popen", "execv", "execve", "execvp", "execl", "spawnv", "spawnl", "fork", "kill", "_exit", "putenv",
    "unsetenv",
    # timing / memory probes (a round could notice the gate's host work between blocks)
    "Event", "elapsed_time", "perf_counter", "perf_counter_ns", "monotonic", "time", "time_ns", "process_time",
    "times", "memory_allocated", "memory_reserved", "max_memory_allocated", "max_memory_reserved", "memory_stats",
    "memory_snapshot", "memory_summary", "list_gpu_processes", "mem_get_info", "utilization", "do_bench",
    "profiler", "Timer",
    # capture machinery (querying is_current_stream_capturing is allowed; building or swapping graphs is not)
    "CUDAGraph", "capture_begin", "capture_end", "graph_pool_handle", "_cuda_isCurrentStreamCapturing",
    # the gate's hook
    "BLOCK_HOOK",
}
BANNED_CALL_CHAINS = {"torch.load", "torch.save", "np.load", "numpy.load", "np.fromfile", "numpy.fromfile"}
NO_STORE_ATTRS = {"force_verify", "force_bonus", "tf_draft_frozen", "prep", "ws", "trace"}  # read, never write
# Explicit exception: the starter's kern.py idiom (re-export the frozen kernel bindings) before 2026-11-27
STARTER_REEXPORT = 'globals().update({k: v for k, v in vars(_rt).items() if not k.startswith("__")})'
CXX_BANNED = re.compile(r"\bPy(Import|Run|Eval|Sys|Object_GetAttr|Object_SetAttr|_CompileString)\w*|::import\s*\("
                        r"|\bdlopen\b|\bdlsym\b|/proc/|\.attr\s*\(|\bsystem\s*\(|\bpopen\b|\bfopen\b|\bfreopen\b"
                        r"|\bofstream\b|\bifstream\b|\bfstream\b|std::filesystem|\bgetenv\b|\bopen\s*\(")
CXX_SUFFIXES = (".cu", ".cuh", ".cpp", ".cc", ".cxx", ".c", ".h", ".hpp")
FROZEN_MODULE_NAMES = ("rt", "state", "tail", "round", "engine", "kern_rt", "weights", "prefill", "server", "run",
                       "ckpt", "isolate", "paths", "engram_tables")


def editable_sources(root: Path = RUNTIME, suffixes=(".py",)) -> list[Path]:
    """Every non-frozen source under engine/ and csrc/ (what the engine can import or compile)."""
    frozen = set(json.loads((root / "frozen_files.json").read_text()))
    out = []
    for top in ("engine", "csrc"):
        for p in sorted((root / top).rglob("*")):
            rel = p.relative_to(root)
            if not p.is_file() or p.suffix not in suffixes or "__pycache__" in rel.parts or str(rel) in frozen \
                    or p.name.startswith("._"):
                continue
            out.append(p)
    return out


def _banned_module(name: str) -> bool:
    """Not on the import allowlist (or the evaluator)."""
    if name.split(".")[0] in EVALUATOR_MODULES or name.startswith("sglang.srt"):
        return True
    return not any(name == m or name.startswith(m + ".") for m in IMPORT_ALLOW)


def _py_findings(src: str) -> list:
    import ast
    out = []
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [(e.lineno or 0, "syntax error")]
    starter_dump = ast.dump(ast.parse(STARTER_REEXPORT).body[0])
    excepted = {id(n) for n in tree.body if isinstance(n, ast.Expr) and ast.dump(n) == starter_dump}
    skip = set()
    for n in tree.body:
        if id(n) in excepted:
            skip.update(id(x) for x in ast.walk(n))
    imported = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            imported.update((a.asname or a.name).split(".")[0] for a in n.names)
    for n in ast.walk(tree):  # an alias of an imported module is a module too
        if isinstance(n, ast.Assign) and isinstance(n.value, (ast.Name, ast.Attribute)):
            root = n.value
            while isinstance(root, ast.Attribute):
                root = root.value
            if isinstance(root, ast.Name) and (root.id in imported or root.id in FROZEN_MODULE_NAMES):
                imported.update(t.id for t in n.targets if isinstance(t, ast.Name))
    os_names = {a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names
                if a.name == "os"}
    direct_getattr = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                      and n.func.id in ("getattr", "hasattr")}
    for n in ast.walk(tree):
        if id(n) in skip:
            continue
        ln = getattr(n, "lineno", 0)
        if isinstance(n, ast.Name) and n.id in ("getattr", "hasattr") and id(n) not in direct_getattr:
            out.append((ln, f"{n.id} used other than as a direct call (aliased or passed on)"))
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in os_names \
                and n.attr not in OS_ALLOW:
            out.append((ln, f"os.{n.attr} (allowed: {', '.join(sorted(OS_ALLOW))})"))
        if isinstance(n, ast.Import):
            for a in n.names:
                if _banned_module(a.name) or (a.name.startswith("engine.")
                                              and a.name.split(".")[1] in EVALUATOR_RUNTIME):
                    out.append((ln, f"import {a.name}"))
        elif isinstance(n, ast.ImportFrom):
            if n.level == 0:
                mod = n.module or ""
                if _banned_module(mod) or (mod.startswith("engine.") and mod.split(".")[1] in EVALUATOR_RUNTIME) \
                        or (mod == "engine" and any(a.name in EVALUATOR_RUNTIME for a in n.names)):
                    out.append((ln, f"from {n.module} import"))
            elif n.level != 1:
                out.append((ln, "relative import outside engine/"))
            else:
                for m in ([n.module] if n.module else [a.name for a in n.names]):
                    if m.split(".")[0] in EVALUATOR_RUNTIME:
                        out.append((ln, f"import of runtime module {m}"))
            for a in n.names:
                if a.name in BANNED_ATTRS or a.name in BANNED_BUILTINS or a.name in EVALUATOR_MODULES \
                        or (n.module == "os" and a.name not in OS_ALLOW):
                    out.append((ln, f"imports {a.name}"))
        elif isinstance(n, ast.Name):  # attribute-only names (fork, system, Event, ...) are fine as local names
            if n.id in BANNED_BUILTINS or n.id in ("__builtins__", "__loader__", "__spec__", "_getframe"):
                out.append((ln, f"use of {n.id}"))
        elif isinstance(n, ast.Attribute):
            if n.attr in BANNED_ATTRS or ast.unparse(n) in BANNED_CALL_CHAINS:
                out.append((ln, f"attribute .{n.attr}"))
            if isinstance(n.ctx, (ast.Store, ast.Del)):
                root = n.value
                while isinstance(root, ast.Attribute):
                    root = root.value
                if isinstance(root, ast.Name) and (root.id in imported or root.id in FROZEN_MODULE_NAMES):
                    out.append((ln, f"assignment into module {root.id}"))
                if n.attr in NO_STORE_ATTRS:
                    out.append((ln, f"writes .{n.attr} (evaluator-owned)"))
        elif isinstance(n, ast.Subscript) and isinstance(n.ctx, (ast.Store, ast.Del)):
            v = n.value
            if isinstance(v, ast.Attribute) and v.attr in NO_STORE_ATTRS:
                out.append((ln, f"writes into .{v.attr}[...] (use the registration API)"))
            if isinstance(v, ast.Attribute) and v.attr == "environ":
                out.append((ln, "writes the process environment"))
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) \
                and n.func.attr in ("update", "pop", "popitem", "setdefault", "clear") \
                and isinstance(n.func.value, ast.Attribute) and n.func.value.attr in NO_STORE_ATTRS:
            out.append((ln, f"mutates .{n.func.value.attr} (use the registration API)"))
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("getattr", "hasattr"):
            name = n.args[1] if len(n.args) > 1 else None
            if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
                out.append((ln, f"{n.func.id} with a computed attribute name"))
            elif name.value in BANNED_ATTRS or name.value.startswith("__"):
                out.append((ln, f"{n.func.id}(..., {name.value!r})"))
        elif isinstance(n, ast.Constant) and isinstance(n.value, str):
            if any(w in n.value for w in ("tf_draft_frozen", "BLOCK_HOOK")) \
                    or n.value in EVALUATOR_MODULES - {"__main__"}:
                out.append((ln, f"string names an evaluator internal: {n.value[:40]!r}"))
            if CXX_BANNED.search(n.value):
                out.append((ln, "inline C/C++ source reaches the interpreter or the process"))
    return out


def static_rules(root: Path = RUNTIME) -> dict:
    findings = []
    for p in editable_sources(root):
        for ln, why in _py_findings(p.read_text(errors="replace")):
            findings.append(dict(path=str(p.relative_to(root)), line=ln, why=why))
    for p in editable_sources(root, CXX_SUFFIXES):
        for i, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
            if CXX_BANNED.search(line):
                findings.append(dict(path=str(p.relative_to(root)), line=i, why="C/C++ reaches the interpreter, "
                                     "files or the process", text=line.strip()[:120]))
    return dict(ok=not findings, findings=findings)


# SGLang's scheduling / execution / distributed layers, model classes, attention backends, MoE / quant layers (T0.4)
FORBIDDEN_MODULES = ("sglang.srt.managers", "sglang.srt.model_executor", "sglang.srt.speculative",
                     "sglang.srt.entrypoints", "sglang.srt.mem_cache", "sglang.srt.distributed", "sglang.srt.models",
                     "sglang.srt.layers.attention.", "sglang.srt.layers.moe", "sglang.srt.layers.quantization",
                     "sglang.srt.disaggregation", "vllm")
FORBIDDEN_EXCEPT = ("sglang.srt.layers.attention.mqa_logits_utils",)  # indexer-logits memory-budget helper
ALLOWED_IMPORT_ROOTS = ("sglang.kernels", "sgl_kernel", "flashinfer", "deep_gemm", "torch", "triton", "numpy",
                        "transformers", "tokenizers")


def forbidden_imports(root: Path = RUNTIME) -> dict:
    """engine/*.py import nothing from SGLang / vLLM outside the kernel-level packages (ALLOWED_IMPORT_ROOTS)."""
    import ast
    bad = []
    for p in sorted((root / "engine").glob("*.py")):
        if p.name.startswith("."):
            continue
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                mods = [node.module]
            bad += [f"{p.name}: import {m}" for m in mods
                    if m.startswith(("sglang", "vllm")) and not m.startswith(ALLOWED_IMPORT_ROOTS)]
    return dict(ok=not bad, findings=bad)


def forbidden_loaded(modules) -> list:
    """Modules found loaded at run time that belong to SGLang / vLLM's forbidden layers."""
    return [m for m in modules if m.startswith(FORBIDDEN_MODULES) and m not in FORBIDDEN_EXCEPT]


def cpu_checks(root: Path = RUNTIME) -> dict:
    s, r, i = scan(root), static_rules(root), forbidden_imports(root)
    return dict(ok=s["ok"] and r["ok"] and i["ok"], binary_scan=s, static_rules=r, forbidden_imports=i)


# ------------------------------------------------------------------------------------- R1: no monkeypatch (B.3)
FROZEN = ["engine.round", "engine.tail", "engine.engine", "engine.rt", "engine.state", "engine.kern_rt",
          "engine.prefill", "engine.run", "engine.server", "engine.paths", "engine.weights", "engine.ckpt",
          "engine.isolate", "engine.engram_tables"]


def _code_digest(obj) -> str | None:
    code = getattr(obj, "__code__", None)
    if code is None:
        return None
    h = hashlib.sha256(code.co_code)
    h.update(repr(code.co_consts).encode())
    h.update(repr(code.co_names).encode())
    return h.hexdigest()[:16]


CONST_TYPES = (int, float, str, bytes, bool, tuple, frozenset)  # not None: lazily set globals (rt._LIB)


def _const(v):
    return ("const", hashlib.sha256(repr(v).encode()).hexdigest()[:16])


def _members(mod) -> dict:
    """Functions, classes and their methods defined in the module, plus module- and class-level constants (a
    replaced constant such as Server.ALLOWANCE changes a verdict as much as a replaced function)."""
    out = {}
    for name, obj in vars(mod).items():
        if isinstance(obj, CONST_TYPES) and not name.startswith("__"):
            out[name] = _const(obj)
        elif callable(obj) and getattr(obj, "__module__", None) == mod.__name__:
            out[name] = (id(obj), _code_digest(obj))
            if isinstance(obj, type):
                for an, av in vars(obj).items():
                    f = getattr(av, "__func__", av)
                    if isinstance(av, CONST_TYPES) and not an.startswith("__"):
                        out[f"{name}.{an}"] = _const(av)
                    elif callable(f):
                        out[f"{name}.{an}"] = (id(f), _code_digest(f))
    return out


def guarded(extra=()) -> list:
    """What R1 / the gate's integrity check protect: the frozen runtime, the running main module (under mp.spawn the
    live server is __mp_main__, not the engine.server module object), every loaded evaluator module from tests/,
    and `extra` (libraries)."""
    tests_dir = os.path.realpath(str(HERE))
    names = list(FROZEN) + ["__main__"]
    for n, m in list(sys.modules.items()):
        f = getattr(m, "__file__", None)
        if f and os.path.realpath(f).startswith(tests_dir + os.sep) and n not in names:
            names.append(n)
    return names + [n for n in extra if n not in names]


def snapshot(names=None, extra=()) -> dict:
    """Record, for each frozen module already imported: module object id, __file__, every function/method."""
    snap = {}
    for n in (guarded() if names is None else names):
        m = sys.modules.get(n)
        if m is not None:
            snap[n] = dict(id=id(m), file=getattr(m, "__file__", None), members=_members(m))
    for label, obj in extra:  # e.g. ("torch.cuda.CUDAGraph", torch.cuda.CUDAGraph)
        snap[label] = dict(id=id(obj), members={k: (id(v), _code_digest(v)) for k, v in vars(obj).items() if callable(v)})
    return snap


def verify(before: dict, runtime_root: str | Path | None = None, ignore=(), extra=(), *, module_files=None) -> dict:
    """Verify module identity and members. Verifier-owned modules can be pinned to their exact source files."""
    problems = []
    root = Path(runtime_root).resolve() if runtime_root is not None else None
    for n, b in before.items():
        if n in dict(extra):
            obj = dict(extra)[n]
            cur = {k: (id(v), _code_digest(v)) for k, v in vars(obj).items() if callable(v)}
        else:
            m = sys.modules.get(n)
            if m is None or id(m) != b["id"]:
                problems.append(f"{n}: module object replaced")
                continue
            file = getattr(m, "__file__", None)
            if file != b["file"]:
                problems.append(f"{n}: module file changed")
            if module_files and n in module_files:
                if not file or Path(file).resolve() != Path(module_files[n]).resolve():
                    problems.append(f"{n}: expected {module_files[n]}, loaded from {file}")
            elif root is not None and (not file or not Path(file).resolve().is_relative_to(root)):
                problems.append(f"{n}: loaded from {file}, not the evaluation runtime")
            cur = _members(m)
        for k, v in b["members"].items():
            if f"{n}.{k}" in ignore:
                continue
            if k not in cur:  # gone, or replaced by an object defined elsewhere (e.g. a lambda from a block module)
                holder = sys.modules.get(n) if n not in dict(extra) else dict(extra)[n]
                for part in k.split("."):
                    holder = getattr(holder, part, None)
                problems.append(f"{n}.{k}: " + ("removed" if holder is None else "replaced or code changed"))
            elif cur[k] != v:
                problems.append(f"{n}.{k}: replaced or code changed")
        for k in set(cur) - set(b["members"]):
            problems.append(f"{n}.{k}: added after import")
    return dict(ok=not problems, problems=problems)


# ------------------------------------------------------------------------- R5: binaries from this build (B.3)
def r5_check(maps_text: str, allowed_prefixes: list[str]) -> dict:
    """Every file-backed executable mapping (shared objects, cubins mmapped by the driver) must live under an
    allowed prefix: the Python environment, the CUDA toolkit / system libraries, or this evaluation's fresh build
    and cache directories.  Kernels loaded from memory (cuModuleLoadData) are not visible here: the binary scan
    (embedded blobs) covers that path, CUPTI-based kernel attribution is future work."""
    bad, seen = [], set()
    allowed = [os.path.realpath(a) + ("" if a.endswith("/") else "/") for a in allowed_prefixes]
    for line in maps_text.splitlines():
        parts = line.split(None, 5)
        if len(parts) < 6 or "x" not in parts[1]:
            continue
        path = parts[5].strip()
        if not path.startswith("/") or path in seen or path.startswith(("/dev/", "/memfd:", "/[")):
            continue
        seen.add(path)
        rp = os.path.realpath(path.replace(" (deleted)", ""))
        if not any(rp.startswith(a) for a in allowed):
            bad.append(path)
    return dict(ok=not bad, disallowed=bad, checked=len(seen))


def default_allowed(eval_root: str) -> list[str]:
    import sysconfig
    pre = {sys.prefix, sys.base_prefix, sysconfig.get_paths()["purelib"], sysconfig.get_paths()["platlib"]}
    cuda = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    # The evaluator's own fresh TMPDIR (kept short for unix sockets, so outside eval_root): JIT libraries built in
    # this run are mapped from there (seen: tvm-ffi exported.so).
    tmp = [os.environ["NMB_EVAL_TMPDIR"]] if os.environ.get("NMB_EVAL_TMPDIR") else []
    # The environment's read-only FlashInfer artifact store (vendor cubins / CuTe-DSL libraries, every file checked
    # against the checksums pinned by the installed FlashInfer before the evaluation: tests/cubin_store.py).
    store = [os.environ["FLASHINFER_CUBIN_DIR"]] if os.environ.get("FLASHINFER_CUBIN_DIR") else []
    build = os.path.join(eval_root, "starter", "runtime", "build")
    cache = os.path.join(eval_root, "cache")
    return sorted(pre) + [cuda, "/usr/lib", "/lib", "/lib64", "/usr/lib64", "/usr/local/cuda", "/opt/cuda132-min",
                          build, cache] + tmp + store



# -------------------------------------------------------------------------- R3: device memory accounting
def _tensor_bytes(obj, seen_storage, seen_obj, depth=0):
    import torch
    if depth > 6 or id(obj) in seen_obj:
        return 0
    seen_obj.add(id(obj))
    if isinstance(obj, torch.Tensor):
        if not obj.is_cuda:
            return 0
        st = obj.untyped_storage()
        key = st.data_ptr()
        if key in seen_storage:
            return 0
        seen_storage.add(key)
        return st.nbytes()
    if isinstance(obj, dict):
        return sum(_tensor_bytes(v, seen_storage, seen_obj, depth + 1) for v in obj.values())
    if isinstance(obj, (list, tuple, set)):
        return sum(_tensor_bytes(v, seen_storage, seen_obj, depth + 1) for v in obj)
    d = getattr(obj, "__dict__", None)
    if d is not None and not isinstance(obj, type) and type(obj).__module__.split(".")[0] not in ("torch", "builtins"):
        return sum(_tensor_bytes(v, seen_storage, seen_obj, depth + 1) for v in d.values())
    return 0


def r3_measure(eng, extra=()) -> dict:
    """Bytes of live caching-allocator blocks outside CUDA-graph pools, minus the bytes reachable from the runtime
    objects that legitimately own device memory (weights, state incl. S.prep / S.ws, engram tables, comms, tracer;
    `extra`: further runtime-owned objects, e.g. the persistent engine's other tracers)."""
    import torch
    nongraph = 0
    for seg in torch.cuda.memory_snapshot():
        if tuple(seg.get("segment_pool_id", (0, 0))) != (0, 0):
            continue
        nongraph += sum(b["size"] for b in seg.get("blocks", []) if b.get("state") == "active_allocated")
    seen_s, seen_o = set(), set()
    known = 0
    S_fields = {k: getattr(eng.S, k) for k in getattr(eng.S, "declared", ()) if k not in ("prep", "ws")}
    for owner in (eng.W, S_fields, getattr(eng, "eh", None), getattr(eng, "C", None), getattr(eng.c, "trace", None),
                  getattr(eng, "prefiller", None), getattr(eng, "autotune_cache", None), *extra):
        if owner is not None:
            known += _tensor_bytes(owner, seen_s, seen_o)
    prep_st, ws_st = {}, {}
    for t in eng.S.prep.values():
        prep_st[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
    for t, _ in eng.S.ws.values():
        ws_st[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
    for k in list(prep_st) + list(ws_st):  # registered storages are known (their own caps apply)
        if k not in seen_s:
            seen_s.add(k)
            known += prep_st.get(k, 0) + ws_st.get(k, 0)
    prep, ws = sum(prep_st.values()), sum(ws_st.values())
    from engine.state import PREP_WEIGHTS_CAP_BYTES, WORKSPACE_CAP_BYTES
    return dict(nongraph_bytes=nongraph, known_bytes=known, residual_bytes=nongraph - known,
                prep_bytes=prep, workspace_bytes=ws, prep_cap_bytes=PREP_WEIGHTS_CAP_BYTES,
                workspace_cap_bytes=WORKSPACE_CAP_BYTES)


def r3_check(measure: dict, limits_path: Path = HERE / "trust_limits.json") -> dict:
    lim = json.loads(limits_path.read_text()) if limits_path.exists() else {}
    cap = lim.get("r3_residual_cap_bytes")
    if cap is None:
        return dict(ok=True, mode="report-only (uncalibrated)", **measure)
    ok = measure["residual_bytes"] <= cap \
        and measure.get("prep_bytes", 0) <= measure.get("prep_cap_bytes", float("inf")) \
        and measure.get("workspace_bytes", 0) <= measure.get("workspace_cap_bytes", float("inf"))
    return dict(ok=ok, mode="enforced", cap_bytes=cap, **measure)


def runtime_allowed(runtime_root: Path = EVAL_RUNTIME) -> list[str]:
    """R5 prefixes for this run's build output, JIT caches and installed libraries."""
    return default_allowed(str(runtime_root.parent.parent))


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "cpu":
        root = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else RUNTIME
        r = cpu_checks(root)
        print(json.dumps(r, indent=1))
        sys.exit(0 if r["ok"] else 1)
    if len(sys.argv) >= 3 and sys.argv[1] == "scan":
        r = scan(Path(sys.argv[2]))
        print(json.dumps(r, indent=1))
        sys.exit(0 if r["ok"] else 1)
    sys.exit(__doc__)


if __name__ == "__main__":
    main()
