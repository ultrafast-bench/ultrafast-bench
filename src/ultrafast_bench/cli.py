#!/usr/bin/env python3
"""UltraFast-Bench launcher: one trial = target x harness x llm x site (docs/profiles.md).

    ufb list
    ufb setup --data-dir /data/ufb [--site my-host] [--dry-run]
    ufb run --target dsv41f --harness codex-continue --llm gpt-6-astra-chatgpt --mode smoke \
        --jobs-dir DIR --job-name NAME [--queue front] [--print] [-- extra harbor args]
    ufb pack --harness codex-command --target dsv41f
    ufb render-compose --target dsv41f [--check]
    ufb target-env --target dsv41f [--site S]        (scripts/run/harbor_run.sh: checks + exports)
    ufb check-harness --dir DIR                       (scripts/run/harbor_run.sh)
    ufb provenance --target dsv41f --harness-dir DIR  (scripts/run/harbor_run.sh)

Profiles are TOML files under configs/{targets,harnesses,llms,sites}/.  Secrets never enter argv, logs or the run
record: keys stay in the host environment, a key file or a private env file and reach Harbor by variable name.
Needs Python >= 3.11 (tomllib): the Harbor venv's python.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import tomllib
from pathlib import Path
from urllib.parse import urlsplit



def logical_abspath(p: str) -> str:
    """Absolute path without resolving symlinks: os.getcwd() is the physical directory, so a relative path is joined
    to the shell's $PWD when that names the same directory."""
    if os.path.isabs(p):
        return os.path.normpath(p)
    cwd = os.environ.get("PWD", "")
    try:
        if not cwd or not os.path.samefile(cwd, os.getcwd()):
            cwd = os.getcwd()
    except OSError:
        cwd = os.getcwd()
    return os.path.normpath(os.path.join(cwd, p))


def _script_path() -> str:
    # Python makes __main__'s __file__ absolute with the physical working directory; argv[0] keeps what was typed.
    try:
        if sys.argv and os.path.samefile(sys.argv[0], __file__):
            return logical_abspath(sys.argv[0])
    except OSError:
        pass
    return logical_abspath(__file__)


SCRIPT = _script_path()
ROOT = Path(SCRIPT).parents[2]
sys.path.insert(0, str(ROOT / "src"))
REG = ROOT / "configs"
EMPTY_HARNESS = "/tmp/ultraspeed-bench-no-harness"
EMPTY_HIDDEN = "/tmp/ultraspeed-bench-no-hidden"   # mounted when no extra harness is used; must stay empty
PACKED_MARKER = ".usb-packed"                         # written by `pack` after the read-only --version check passed
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class UsageError(Exception):
    pass


# ----------------------------------------------------------------------------------------------------------- strings
def expand(s, env: dict[str, str] | None = None, keep: set[str] | frozenset = frozenset()):
    """Expand ${VAR} and ${VAR:-default} (defaults may nest: ${A:-${B:-x}}) from `env`, then the process env.
    Left as is: an unset ${VAR} without a default, and any ${VAR} named in `keep` (the secrets: Harbor substitutes
    ${VAR} in --agent-env values from the harbor process's environment, so their values never reach argv, the run
    record or Harbor's stored config).  Callers report what must be resolved (model, base_url)."""
    if not isinstance(s, str):
        return s
    env = env or {}
    out, i = [], 0
    while i < len(s):
        if not s.startswith("${", i):
            out.append(s[i]); i += 1
            continue
        depth, j = 1, i + 2
        while j < len(s) and depth:
            if s.startswith("${", j):
                depth += 1; j += 2
                continue
            if s[j] == "}":
                depth -= 1
            j += 1
        if depth:                       # unterminated: keep the rest verbatim
            out.append(s[i:]); break
        name, sep, default = s[i + 2:j - 1].partition(":-")
        if _NAME.fullmatch(name) and name in keep:
            out.append("${" + name + "}")
        elif _NAME.fullmatch(name):
            v = env.get(name) or os.environ.get(name)
            out.append(v if v else (expand(default, env, keep) if sep else s[i:j]))
        else:
            out.append(s[i:j])
        i = j
    return "".join(out)


def unresolved(s: str) -> bool:
    return "${" in s


# ----------------------------------------------------------------------------------------------------------- profiles
def names(kind: str) -> list[str]:
    # Skip dot files: macOS writes ._<name> metadata files on SSHFS mounts.
    return sorted(q.stem for q in (REG / kind).glob("*.toml") if not q.name.startswith("."))


def load(kind: str, name: str) -> dict:
    p = REG / kind / f"{name}.toml"
    if not p.is_file():
        raise UsageError(f"no {kind} profile '{name}' ({p}); available: {', '.join(names(kind)) or 'none'}")
    try:
        d = tomllib.loads(p.read_text())
    except tomllib.TOMLDecodeError as e:
        raise UsageError(f"{p}: {e}")
    d["name"] = name
    d["_file"] = str(p.relative_to(ROOT))
    return d


def pick_site(name: str | None, required: bool = True) -> dict | None:
    if name:
        return load("sites", name)
    host = socket.gethostname()
    for n in names("sites"):
        s = load("sites", n)
        if host in s.get("hostnames", []):
            return s
    if required:
        raise UsageError(f"no site profile lists hostname '{host}'; pass --site ({', '.join(names('sites'))})")
    return None


def canonical_task(target: dict) -> Path:
    return ROOT / target["task"]


def task_path(target: dict) -> Path:
    """USB_TASK (a copy of the task directory) wins over the profile's task."""
    return Path(os.environ.get("USB_TASK") or canonical_task(target))


def task_toml(target: dict) -> dict:
    return tomllib.loads((task_path(target) / "task.toml").read_text())


def agents_image(target: dict) -> str:
    for line in (task_path(target) / "environment/Dockerfile").read_text().splitlines():
        if line.startswith("FROM "):
            return next(t for t in line.split()[1:] if not t.startswith("--"))
    raise UsageError(f"{task_path(target)}/environment/Dockerfile has no FROM line")


# ------------------------------------------------------------------------------------------------------------ mounts
def mounts(target: dict, site: dict | None, *, include_verifier: bool = False) -> list[dict]:
    """Resolved data mounts: env override > site override > profile default.

    Shared `[[mount]]` entries are visible to both agent and verifier.
    `[[verifier_mount]]` entries are included only when `include_verifier=True` and never reach the agent container.
    """
    over = (site or {}).get("mounts", {}).get(target["name"], {})
    specs = list(target.get("mount", []))
    if include_verifier:
        specs += list(target.get("verifier_mount", []))
    out = []
    for m in specs:
        src = logical_abspath(os.environ.get(m["env"]) or over.get(m["env"]) or m["default"])
        out.append(dict(m, source=src, target=m["target"] if m["target"] != "@source" else src))
    return out


def link_dest(p: Path) -> str:
    """Where a symlink points, as an absolute path computed without resolving other links."""
    t = os.readlink(p)
    return os.path.normpath(t if os.path.isabs(t) else os.path.join(os.path.dirname(p), t))


def under(path: str, base: str) -> bool:
    return path == base or path.startswith(base.rstrip("/") + "/")


def check_mounts(ms: list[dict]) -> list[str]:
    errs = []
    by_name = {m["name"]: m for m in ms}
    for m in ms:
        src = Path(m["source"])
        if not src.exists():
            if m.get("optional") and not os.environ.get(m["env"]):
                continue
            errs.append(f"mount {m['name']}: {src} missing (set {m['env']})")
            continue
        for r in m.get("require", []):
            if not (src / r).exists():
                errs.append(f"mount {m['name']}: {src / r} missing")
        if m.get("links_within") and by_name.get(m["links_within"], {}).get("target") != by_name.get(
                m["links_within"], {}).get("source"):
            errs.append(f"mount {m['name']}: links_within '{m['links_within']}' must be a mount with target = \"@source\"")
            continue
        if src.is_dir() and m.get("links_within"):
            # In the container this mount sits at its target: a relative link must stay inside it; an absolute link
            # must point into the links_within mount, which is mounted at its host path (target = "@source").
            other = by_name[m["links_within"]]["source"]
            for p in src.rglob("*"):
                if p.is_symlink():
                    absolute = os.path.isabs(os.readlink(p))
                    if not under(link_dest(p), other if absolute else str(src)):
                        errs.append(f"mount {m['name']}: {p} -> {os.readlink(p)} will not resolve in the container")
                        break
    return errs


def render_compose(target: dict, *, verifier: bool = False) -> str:
    q = json.dumps   # YAML accepts JSON strings
    scope = ("separate verifier container only (includes verifier_mount; never used by agent)"
             if verifier else "agent container (never includes verifier_mount)")
    specs = list(target.get("mount", []))
    if verifier:
        specs += list(target.get("verifier_mount", []))
    lines = [
        f"# GENERATED by ufb render-compose --target {target['name']} from {target['_file']}; do not edit.",
        f"# Merged by Harbor for the {scope}.",
        "# Host paths come from the environment of the `harbor run` process (scripts/run/harbor_run.sh exports them).",
        "services:",
        "  main:",
        "    # No external interface. The agent-only, host-enforced proxy is mounted by harbor_run.sh.",
        "    network_mode: none",
        "    # torchrun --standalone resolves gethostname() even for a single-host NCCL group.",
        "    hostname: usb-task",
        "    extra_hosts: {usb-task: 127.0.0.1}",
        "    cap_drop: [NET_RAW, NET_ADMIN]",
        "    security_opt: [no-new-privileges:true]",
        "    volumes:",
    ]
    for m in specs:
        src = f"${{{m['env']}:-{m['default']}}}"
        tgt = src if m["target"] == "@source" else m["target"]
        if m.get("comment"):
            lines += [f"      # {c}" for c in m["comment"].strip().splitlines()]
        lines += ["      - type: bind", f"        source: {q(src)}", f"        target: {q(tgt)}",
                  "        read_only: true", "        bind:", "          create_host_path: false"]
    gpus = int(target["gpus"])
    lines += [
        "      # Extra harness (docs/profiles.md): a self-contained directory with bin/<cli>, read-only at /opt/harness",
        "      # (environment/Dockerfile puts /opt/harness/bin first on PATH).  Unset: an empty directory.",
        "      - type: bind",
        f"        source: {q('${USB_HOST_HARNESS:-' + EMPTY_HARNESS + '}')}",
        "        target: /opt/harness",
        "        read_only: true",
        f"    shm_size: {q(target.get('shm_size', '64gb'))}",
        "    ulimits:",
        "      memlock: -1",
        "      stack: 67108864",
        "    # Explicit GPU selection: the GPUs the site queue granted (USB_GPUS, indices or UUIDs).",
        "    deploy:",
        "      resources:",
        "        reservations:",
        "          devices:",
        "            - driver: nvidia",
        f"              device_ids: [{q('${USB_GPUS:-' + ','.join(map(str, range(gpus))) + '}')}]",
        "              capabilities: [gpu, compute, utility]",
        "",
    ]
    return "\n".join(lines)


def weight_cache_preflight(target: dict, site: dict | None, image: str) -> list[str]:
    """Use the task dependencies and read-only mounts, with no GPU devices or network."""
    task = task_path(target)
    runtime = task / "environment/payload/starter/runtime"
    trusted = task / "tests/trusted/starter/runtime"
    settings = task_toml(target)
    env = settings["environment"].get("env", {})
    verifier_env = {**env, **settings.get("verifier", {}).get("env", {})}
    for name in ("NMB_CKPT", "NMB_WCACHE", "NMB_PY"):
        if not env.get(name) or env[name] != verifier_env.get(name):
            return [f"weight cache: agent and verifier must use the same {name}"]
    for name in ("weights.py", "ckpt.py"):
        try:
            if (runtime / "engine" / name).read_bytes() != (trusted / "engine" / name).read_bytes():
                return [f"weight cache: payload and trusted {name} differ; rebuild the task"]
        except OSError as exc:
            return [f"weight cache: {exc}"]
    command = ["docker", "run", "--rm", "--pull=never", "--runtime=runc", "--network=none", "--read-only",
               "--tmpfs", "/tmp:rw,size=512m", "--tmpfs", "/root/.cache:rw,size=512m",
               "-e", "CUDA_VISIBLE_DEVICES=", "-e", "NVIDIA_VISIBLE_DEVICES=void",
               "-e", "PYTHONDONTWRITEBYTECODE=1"]
    for mount in mounts(target, site):
        command += ["--mount", f"type=bind,source={mount['source']},target={mount['target']},readonly"]
    command += ["--mount", f"type=bind,source={runtime},target=/weight-cache/runtime,readonly",
                "--mount", f"type=bind,source={task / target['weight_cache_check']},target=/weight-cache/check.py,readonly",
                "--entrypoint", env["NMB_PY"], image, "/weight-cache/check.py", "/weight-cache/runtime",
                "--checkpoint", env["NMB_CKPT"], "--cache", env["NMB_WCACHE"], "--world", str(target["gpus"])]
    try:
        checked = subprocess.run(command, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [f"weight cache preflight could not finish: {exc}"]
    if checked.returncode:
        return ["weight cache preflight failed before agent startup: " + (checked.stdout + checked.stderr)[-5000:]]
    return []


def target_preflight(target: dict, site: dict | None, docker: bool = True) -> tuple[list[str], list[str]]:
    """(errors, warnings) for everything about the target that can be checked without a GPU."""
    errs, warns = [], []
    task = task_path(target)
    if not (task / "task.toml").is_file():
        return [f"task {task}: no task.toml"], warns
    errs += check_mounts(mounts(target, site, include_verifier=True))
    for f in target.get("required_task_files", []):
        if not (task / f).exists():
            errs.append(f"task {task}: {f} missing (build it: {target.get('build', 'see the task README')})")
    compose = task / "environment/docker-compose.yaml"
    if not compose.exists() or compose.read_text() != render_compose(target):
        msg = f"{compose} differs from the {target['name']} profile (ufb render-compose --target {target['name']})"
        # Old copied tasks must not silently retain the former, weaker network boundary.
        errs.append(msg)
    if target.get("verifier_mount"):
        vcompose = task / "tests/docker-compose.yaml"
        if not vcompose.exists() or vcompose.read_text() != render_compose(target, verifier=True):
            errs.append(f"{vcompose} differs from the {target['name']} profile (ufb render-compose --target {target['name']})")
        vdf = task / "tests/Dockerfile"
        if vdf.is_file():
            vfrom = next((l.split()[1] for l in vdf.read_text().splitlines() if l.startswith("FROM ")), None)
            if vfrom != agents_image(target):
                errs.append(f"{vdf} FROM image ({vfrom}) differs from environment/Dockerfile ({agents_image(target)})")
    want = task_toml(target).get("environment", {}).get("gpus")
    if want is not None and int(want) != int(target["gpus"]):
        errs.append(f"target {target['name']}: gpus = {target['gpus']} but task.toml [environment] gpus = {want}")
    if docker:
        img = agents_image(target)
        if subprocess.run(["docker", "image", "inspect", img], capture_output=True).returncode != 0:
            errs.append(f"agents image {img} missing on this host (pull the image or see docs/quickstart.md)")
        elif not errs and target.get("weight_cache_check"):
            errs += weight_cache_preflight(target, site, img)
    return errs, warns


# ----------------------------------------------------------------------------------------------------------- harness
def image_slug(target: dict) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", agents_image(target).split("/")[-1])


def harness_dir(h: dict, target: dict) -> str | None:
    """Host directory to mount at /opt/harness, or None for a harness preinstalled in the image."""
    if h.get("agent") == "ultrafast_bench.agents.command:Command":
        return None  # A separately built layer is selected in a private task copy.
    src = h["source"]
    if src == "image":
        return None
    if src == "dir":
        return logical_abspath(expand(h["dir"]))
    if src == "npm":
        # Keyed by the image it was packed in: Node, glibc and the platform packages come from that image.
        cache = os.environ.get("USB_HARNESS_CACHE", "/tmp/ultraspeed-harness")
        return f"{cache}/{h['name']}-{h['version']}--{image_slug(target)}"
    raise UsageError(f"harness {h['name']}: unknown source '{src}' (image | npm | dir)")


def check_harness_dir(d: str) -> list[str]:
    root = logical_abspath(d)
    p = Path(root)
    if not (p / "bin").is_dir():
        return [f"harness dir {d} has no bin/"]
    for q in p.rglob("*"):
        if q.is_symlink():
            # The directory sits at /opt/harness in the container: absolute links break there; relative ones must
            # stay inside.
            if os.path.isabs(os.readlink(q)) or not under(link_dest(q), root):
                return [f"harness dir {d}: {q} -> {os.readlink(q)} will not resolve at /opt/harness"]
    return []


def tree_sha256(d: str) -> tuple[int, str | None]:
    h, n = hashlib.sha256(), 0
    for base, dirs, files in sorted(os.walk(d)):
        dirs.sort()
        linked = [x for x in dirs if os.path.islink(os.path.join(base, x))]   # os.walk does not descend into them
        for f in sorted(files + linked):
            p = os.path.join(base, f)
            data = os.readlink(p).encode() if os.path.islink(p) else open(p, "rb").read()
            h.update(os.path.relpath(p, d).encode() + b"\0" + hashlib.sha256(data).digest())
            n += 1
    return n, (h.hexdigest() if n else None)


# --------------------------------------------------------------------------------------------------------------- llm
def llm_env(llm: dict) -> dict[str, str]:
    """Host environment the llm needs (from an env file / key file); values stay in this process's env only."""
    env: dict[str, str] = {}
    ef = llm.get("env_file")
    if ef:
        path = expand(ef)
        api_key = llm.get("api_key_env")
        has_direct_env = bool(api_key and os.environ.get(api_key)) and not unresolved(expand(llm.get("base_url", ""))) and not unresolved(expand(llm.get("model", "")))
        if unresolved(path) or not Path(path).is_file():
            if not has_direct_env:
                raise UsageError(f"llm {llm['name']}: env file '{ef}' not found (set its variable)")
        else:
            # Only what the file defines or changes: the environment before and after sourcing it, in one shell.
            r = subprocess.run(["bash", "-c", 'env -0; printf "\\0__USB_SPLIT__\\0"; set -a; source "$1" >/dev/null || exit 3; env -0',
                                "_", path], capture_output=True)
            if r.returncode != 0:
                # Shell diagnostics can echo assignments containing credentials.
                raise UsageError(f"llm {llm['name']}: sourcing env file {path} failed (exit {r.returncode})")
            out = r.stdout.decode()
            before, after = out.split("\0__USB_SPLIT__\0", 1)
            parse = lambda t: dict(kv.split("=", 1) for kv in t.split("\0") if "=" in kv)
            b = parse(before)
            env.update({k: v for k, v in parse(after).items()
                        if b.get(k) != v and k not in ("_", "SHLVL", "PWD", "OLDPWD")})
    for prefix in ("", "fallback_"):
        key = llm.get(prefix + "api_key_env")
        key_file = llm.get(prefix + "key_file")
        if key and not (env.get(key) or os.environ.get(key)) and key_file:
            kf = expand(key_file, env)
            if Path(kf).is_file():
                try:
                    env[key] = Path(kf).read_text().strip()
                except OSError as e:
                    raise UsageError(f"llm {llm['name']}: key file {kf}: {e}")
    key, backup = llm.get("api_key_env"), llm.get("fallback_api_key_env")
    if key and not (env.get(key) or os.environ.get(key)) and backup:
        if value := env.get(backup) or os.environ.get(backup):
            env[key] = value
    return env


def redact_url(u: str) -> str:
    """scheme://host[:port]/<redacted>: no userinfo, path or query."""
    s = urlsplit(u)
    host = f"[{s.hostname}]" if s.hostname and ":" in s.hostname else (s.hostname or "")
    return f"{s.scheme}://{host}{f':{s.port}' if s.port else ''}/<redacted>"


# --------------------------------------------------------------------------------------------------------------- run
def build_run(a, target, harness, llm, site) -> tuple[list[str], dict[str, str], dict, list[str]]:
    """Harbor arguments, extra environment for harbor_run.sh, the run record (no secret values) and warnings."""
    from ultrafast_bench.runners.command_harness import AGENT, environment as harness_environment, specification
    if harness.get("agent") == AGENT:
        try:
            specification(harness)
        except ValueError as error:
            raise UsageError(str(error)) from None
        if harness.get("state_dirs"):
            raise UsageError("Persistent command state is supported by the private Modal runner; Docker trial state must not reach its verifier")
    errs: list[str] = []
    cred: list[str] = []   # an --install-only run never calls the model: these only warn there
    warns: list[str] = []
    if llm["api"] not in harness["apis"]:
        errs.append(f"harness {harness['name']} speaks {harness['apis']}, llm {llm['name']} is '{llm['api']}'")
    try:
        env = llm_env(llm)
    except UsageError as e:
        env = {}
        cred.append(str(e))
    key = llm.get("api_key_env")
    if key and not (env.get(key) or os.environ.get(key)):
        cred.append(f"llm {llm['name']}: {key} not set (environment, key_file or env_file)")
        if a.install_only:
            key = None   # Harbor rejects a key variable that is not set, even with --install-only
    base_url = expand(llm.get("base_url", ""), env)
    model = expand(llm["model"], env)
    if unresolved(model):
        errs.append(f"llm {llm['name']}: model '{llm['model']}' has an unset variable")
    if unresolved(base_url):
        cred.append(f"llm {llm['name']}: base_url '{llm['base_url']}' has an unset variable")
        base_url = ""
    if a.install_only:
        warns += [f"install-only, ignored: {e}" for e in cred]
    else:
        errs += cred

    secrets = set(env) | {llm[k] for k in ("api_key_env", "fallback_api_key_env") if llm.get(k)}
    pair = llm.get("harness", {}).get(harness["name"], {})   # settings for this harness x llm pair
    endpoint = harness.get("endpoint", "harbor")
    args = ["--agent", harness["agent"], "-m", model, "--agent-kwarg", f"version={harness['version']}"]
    for k, v in {**harness.get("kwargs", {}), **pair.get("kwargs", {})}.items():
        args += ["--agent-kwarg", f"{k}={expand(v, env, secrets) if isinstance(v, str) else json.dumps(v)}"]
    if endpoint == "harbor":           # Harbor's own connection handling (Claude Code, Codex, Kimi Code)
        if base_url:
            args += ["--base-url", base_url]
        if key:
            args += ["--api-key-name", key]
        if llm.get("api_format"):
            args += ["--api-format", llm["api_format"]]
    elif endpoint == "kwargs":         # repository agents read endpoint_url / key_env from constructor kwargs
        if base_url:
            args += ["--agent-kwarg", f"endpoint_url={base_url}"]   # Harbor reserves `base_url`
        if key:
            args += ["--agent-kwarg", f"key_env={key}", "--agent-env", f"{key}=${{{key}}}"]
    else:
        errs.append(f"harness {harness['name']}: endpoint must be 'harbor' or 'kwargs', not '{endpoint}'")
    backup = llm.get("fallback_api_key_env")
    if backup and (env.get(backup) or os.environ.get(backup)):
        args += ["--agent-kwarg", f"fallback_key_env={backup}", "--agent-env", f"{backup}=${{{backup}}}"]
    if cred and a.install_only:
        args += ["--skip-credential-checks"]
    hosts = list(llm.get("allow_hosts", []))
    host = urlsplit(base_url).hostname if base_url else None
    if host and host not in hosts:
        hosts.append(host)
    for h in hosts:
        args += ["--allow-agent-host", h]
    agent_env = {**(site or {}).get("agent_env", {}), **harness_environment(harness), **llm.get("agent_env", {}),
                 **pair.get("env", {})}
    if target.get("task_env_sh"):
        agent_env["USB_TASK_ENV_SH"] = target["task_env_sh"]
    for k, v in agent_env.items():
        args += ["--agent-env", f"{k}={expand(v, env, secrets)}"]
    for p in target.get("artifacts", []):
        args += ["--artifact", p]

    timeout = float(task_toml(target)["agent"]["timeout_sec"])
    smoke = target.get("smoke", {})
    if a.mode == "smoke":
        args += ["--agent-env", "USB_RUN_MODE=smoke"]
        if a.budget_hours is not None:
            errs.append("--budget-hours applies to --mode full only")
        if not smoke.get("instruction"):
            errs.append(f"target {target['name']}: no [smoke] instruction")
        else:
            args += ["--extra-instruction-path", str(ROOT / smoke["instruction"])]
        seconds = float(smoke.get("agent_seconds", 600))
    else:
        full = target.get("full", {}).get("agent_seconds")
        if a.budget_hours is not None:
            if a.budget_hours <= 0:
                errs.append("--budget-hours must be > 0")
            seconds = a.budget_hours * 3600
        else:
            seconds = float(full) if full else timeout   # target's [full] agent_seconds, else the task's own timeout
    if a.verify == "dry":
        if not target.get("dry_verify_env"):
            errs.append(f"target {target['name']}: no dry_verify_env; use --verify full")
        for kv in target.get("dry_verify_env", []):
            args += ["--verifier-env", kv]
    args += ["--agent-timeout-multiplier", f"{seconds / timeout:.6g}"]
    if harness.get("agent") == AGENT:
        args += ["--agent-kwarg", f"profile={harness['name']}", "--agent-kwarg", f"budget_seconds={seconds}"]
    if a.install_only:
        args += ["--install-only"]
    args += ["--jobs-dir", logical_abspath(a.jobs_dir), "--job-name", a.job_name]

    hdir = harness_dir(harness, target)
    # USB_HOST_HARNESS always set ("" = none): a value left in the caller's shell must not mount a stale directory.
    run_env = {**env, **{k: expand(v, env) for k, v in llm.get("host_env", {}).items()}, "USB_TARGET": target["name"],
               "USB_HOST_HARNESS": hdir or ""}
    if site:
        run_env["USB_SITE"] = site["name"]
    if harness.get("agent") == AGENT and key:
        run_env["USB_MODEL_METER"] = json.dumps(dict(model=model.split("/", 1)[-1], base_url=base_url,
                                                     key_env=key, api=llm["api"]))
    if hdir:
        if not Path(hdir).is_dir():
            how = (f"ufb pack --harness {harness['name']} --target {target['name']}"
                   if harness["source"] == "npm" else "set its dir")
            errs.append(f"harness {harness['name']}: {hdir} missing ({how})")
        elif harness["source"] == "npm" and not (Path(hdir) / PACKED_MARKER).exists():
            errs.append(f"harness {harness['name']}: {hdir} is an unfinished pack (remove it, rerun ufb pack)")
        else:
            errs += check_harness_dir(hdir)
    if errs:
        raise UsageError("\n".join(errs))

    shown = list(args) + list(a.extra)
    if base_url and unresolved(llm.get("base_url", "")):   # from a private env file: record scheme + host only
        shown = [x.replace(base_url, redact_url(base_url)) for x in shown]
    record = dict(
        created_utc=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        repo_commit=git_head(),
        profile_sha256={d["_file"]: file_sha256(d["_file"]) for d in (target, harness, llm, site) if d},
        target=dict(name=target["name"], task=str(task_path(target))),
        harness=dict(name=harness["name"], agent=harness["agent"], version=harness["version"],
                     source=harness["source"], endpoint=endpoint, dir=hdir),
        llm=dict(name=llm["name"], model=model, api=llm["api"], base_url_host=host, key_env=key),
        site=(site or {}).get("name"), mode=a.mode, verify=a.verify, agent_seconds=round(seconds),
        harbor_args=shown,   # keys appear only as variable names / ${VAR}
    )
    seed_file = task_path(target) / "seed.json"
    if seed_file.is_file():
        seed = json.loads(seed_file.read_text())
        record["seed"] = {k: seed[k] for k in ("kind", "source_runtime", "source_sha256", "runtime_sha256",
                                               "source_notes_sha256", "verifier_sha256")}
    return args + list(a.extra), run_env, record, warns


def git_head() -> str | None:
    """Best effort: on a GPU host the worktree's .git may point at another machine's path, and over SSHFS git is slow;
    the record also carries the content hash of every profile it used."""
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True, timeout=10).stdout.strip()
    except Exception:
        return None


def file_sha256(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------------------- commands
def cmd_list(a):
    for kind in ("targets", "harnesses", "llms", "sites"):
        print(f"{kind}:")
        for n in names(kind):
            d = load(kind, n)
            if kind == "targets":
                info = f"{d['task']}  gpus={d['gpus']}  ({d.get('summary', '')})"
            elif kind == "harnesses":
                info = (f"{d['agent']} {d['version']} [{d['source']}] endpoint={d.get('endpoint', 'harbor')} "
                        f"apis={','.join(d['apis'])}")
            elif kind == "llms":
                info = f"{d['model']} [{d['api']}]" + (f" via {d['base_url']}" if d.get("base_url") else "")
            else:
                parts = " ".join(f"{k}={v}" for k, v in d.get("queue", {}).get("partitions", {}).items())
                info = f"hosts={','.join(d.get('hostnames', []))} {parts}"
            print(f"  {n:26s} {info}")


def cmd_render(a):
    t = load("targets", a.target)
    base = Path(a.task_dir or canonical_task(t))
    pairs = [(base / "environment/docker-compose.yaml", render_compose(t, verifier=False))]
    if t.get("verifier_mount"):
        pairs.append((base / "tests/docker-compose.yaml", render_compose(t, verifier=True)))
    for out, text in pairs:
        if a.check:
            if not out.exists() or out.read_text() != text:
                raise UsageError(f"{out} is out of date: ufb render-compose --target {a.target}")
            print(f"compose OK {out}")
        else:
            out.write_text(text)
            print(f"wrote {out}")


def cmd_target_env(a):
    """Check the target, then print shell exports of the task path, the data mounts and the default GPUs."""
    t = load("targets", a.target)
    site = pick_site(a.site, required=bool(a.site))
    errs, warns = target_preflight(t, site)
    for w in warns:
        print(f"usb: warning: {w}", file=sys.stderr)
    if errs:
        raise UsageError("\n".join(errs))
    print(f"export USB_TASK={shlex.quote(str(task_path(t)))}")
    for m in mounts(t, site, include_verifier=True):
        print(f"export {m['env']}={shlex.quote(m['source'])}")
    print(f": \"${{USB_GPUS:={','.join(map(str, range(int(t['gpus']))))}}}\"; export USB_GPUS")


def cmd_check_harness(a):
    errs = check_harness_dir(a.dir)
    if errs:
        raise UsageError("\n".join(errs))


def cmd_provenance(a):
    t = load("targets", a.target)
    image = agents_image(t)
    img = json.loads(subprocess.check_output(["docker", "image", "inspect", image]))[0]
    n, h = tree_sha256(a.harness_dir)
    bins = sorted(os.listdir(Path(a.harness_dir) / "bin")) if (Path(a.harness_dir) / "bin").is_dir() else []
    json.dump(dict(target=t["name"], task=str(task_path(t)), agents_image=image, agents_image_id=img["Id"],
                   agents_image_labels=img["Config"]["Labels"], harness_dir=a.harness_dir, harness_bin=bins,
                   harness_files=n, harness_tree_sha256=h), sys.stdout, indent=1)
    print()


def cmd_pack(a):
    h, t = load("harnesses", a.harness), load("targets", a.target)
    if h.get("agent") == "ultrafast_bench.agents.command:Command":
        from ultrafast_bench.runners.harness_image import build_docker
        print(build_docker(h, agents_image(t)))
        return
    if h["source"] != "npm":
        raise UsageError(f"harness {h['name']} has source '{h['source']}'; only npm harnesses are packed")
    out = Path(harness_dir(h, t))
    if (out / PACKED_MARKER).exists():
        print(f"already packed: {out}")
        return
    if out.exists():
        raise UsageError(f"{out} exists without {PACKED_MARKER} (an unfinished pack): remove it and rerun")
    subprocess.run(["bash", str(ROOT / "scripts/harness/pack_node_harness.sh"), h["npm"], h["bin"], str(out)],
                   check=True, env={**os.environ, "USB_PACK_IMAGE": agents_image(t)})
    (out / PACKED_MARKER).write_text(json.dumps(dict(npm=h["npm"], image=agents_image(t),
                                                     packed_utc=dt.datetime.now(dt.UTC).isoformat()), indent=1))
    print(f"packed {out}")


def cmd_run(a):
    if a.queue and os.environ.get("USB_IN_QUEUE"):
        raise UsageError("--queue inside a queue ticket would nest tickets (USB_IN_QUEUE is set)")
    target, harness, llm = load("targets", a.target), load("harnesses", a.harness), load("llms", a.llm)
    site = pick_site(a.site, required=not a.print)
    args, run_env, record, warns = build_run(a, target, harness, llm, site)
    t_errs, t_warns = target_preflight(target, site, docker=not a.print)
    for w in warns + t_warns:
        print(f"usb: warning: {w}", file=sys.stderr)
    harbor_run = str(ROOT / "scripts/run/harbor_run.sh")
    if a.print:
        print(json.dumps(record, indent=1))
        print("env:", " ".join(sorted(run_env)), "(values not shown)")
        for e in t_errs:
            print(f"preflight (would stop a real run): {e}")
        print(shlex.join(["bash", harbor_run] + record["harbor_args"]))
        return
    if t_errs:
        raise UsageError("\n".join(t_errs))
    if a.queue:
        # Re-enter this command inside one GPU-queue ticket; every check above has passed.  The ticket's
        # CUDA_VISIBLE_DEVICES becomes USB_GPUS; USB_IN_QUEUE refuses a second --queue.
        q = site.get("queue") or {}
        parts = q.get("partitions", {})
        if a.queue not in parts or not q.get("command") or not q.get("dir"):
            raise UsageError(f"site {site['name']}: [queue] needs command, dir and partitions.{a.queue}")
        gpus = parts[a.queue]
        if len(gpus.split(",")) != int(target["gpus"]):
            raise UsageError(f"partition {a.queue} has GPUs {gpus}; target {target['name']} needs {target['gpus']}")
        argv, rest = [], iter(sys.argv[1:])
        for x in rest:
            if x == "--queue":
                next(rest, None)
            elif not x.startswith("--queue="):
                argv.append(x)
        # Absolute jobs dir: the ticket may start in another working directory.
        argv = [logical_abspath(x) if i and argv[i - 1] == "--jobs-dir" else
                ("--jobs-dir=" + logical_abspath(x[11:]) if x.startswith("--jobs-dir=") else x)
                for i, x in enumerate(argv)]
        inner = "export USB_IN_QUEUE=1; exec " + shlex.join([sys.executable, SCRIPT] + argv)
        cmd = [q["command"], "run", "--queue-dir", q["dir"], "--label", f"usb-{a.job_name}",
               "--partition", a.queue, "--gpus", gpus, "--", "bash", "-lc", inner]
        os.execvp(cmd[0], cmd)
    jobs = Path(logical_abspath(a.jobs_dir))
    jobs.mkdir(parents=True, exist_ok=True)
    if harness.get("agent") == "ultrafast_bench.agents.command:Command":
        from ultrafast_bench.runners.harness_image import docker_image, prepare_task
        image = docker_image(harness, agents_image(target))
        if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode:
            raise UsageError(f"Prepare the command layer first: ufb pack --harness {harness['name']} --target {target['name']}")
        prepared = prepare_task(task_path(target), jobs / f"{a.job_name}.task", image)
        run_env["USB_TASK"] = str(prepared)
        record["target"]["task"] = str(prepared)
        record["harness"]["derived_image"] = image
    rec = jobs / f"{a.job_name}.usb.json"
    rec.write_text(json.dumps(record, indent=1) + "\n")
    env = {**os.environ, **run_env, "HARBOR": site["harbor"], "USB_PY": sys.executable}
    print(f"usb: {target['name']} x {harness['name']} x {llm['name']} on {site['name']}, mode {a.mode}, "
          f"record {rec}", flush=True)
    os.execvpe("bash", ["bash", harbor_run] + args, env)


def cmd_setup(a) -> None:
    from ultrafast_bench.setup_docker import run_setup

    target = load("targets", a.target)
    image = a.image or agents_image(target)
    try:
        run_setup(
            root=ROOT,
            target_name=target["name"],
            data_dir=Path(logical_abspath(a.data_dir)),
            site_name=a.site,
            image=image,
            hf_dataset=a.hf_dataset,
            hf_model=a.hf_model,
            nsys_dir=a.nsys,
            force_site=a.force_site,
            skip_download=a.skip_download,
            skip_pull=a.skip_pull,
            skip_task=a.skip_task,
            skip_weights_cache=a.skip_weights_cache,
            dry_run=a.dry_run,
        )
    except ValueError as e:
        raise UsageError(str(e))
    except subprocess.CalledProcessError as e:
        raise UsageError(f"setup step failed (exit {e.returncode}): {shlex.join(e.cmd)}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    sub = p.add_subparsers(dest="cmd", required=True)
    add = lambda name: sub.add_parser(name, allow_abbrev=False)
    add("list").set_defaults(f=cmd_list)
    r = add("setup")
    r.add_argument("--data-dir", required=True, help="local directory for benchmark data, checkpoint, and weights_cache")
    r.add_argument("--site", default="my-host", help="site profile name to write under configs/sites/<site>.toml")
    r.add_argument("--target", default="dsv41f", help="target profile (default: dsv41f)")
    r.add_argument("--image", default=None, help="override base Docker image (default: task Dockerfile FROM image)")
    r.add_argument("--hf-dataset", default="A-suozhang/ultrafast-bench-data", help="HF dataset repo for reference data & cubins")
    r.add_argument("--hf-model", default="deepseek-ai/DeepSeek-V4.1-Flash", help="HF model repo for checkpoint")
    r.add_argument("--nsys", default=None, help="host Nsight Systems install dir (auto-detected if omitted)")
    r.add_argument("--force-site", action="store_true", help="overwrite existing configs/sites/<site>.toml")
    r.add_argument("--skip-download", action="store_true", help="skip Hugging Face downloads")
    r.add_argument("--skip-pull", action="store_true", help="skip docker pull")
    r.add_argument("--skip-task", action="store_true", help="skip build_harbor_task.sh")
    r.add_argument("--skip-weights-cache", action="store_true", help="skip build_weights_cache.sh")
    r.add_argument("--dry-run", action="store_true", help="print planned steps without modifying anything")
    r.set_defaults(f=cmd_setup)
    r = add("render-compose"); r.add_argument("--target", required=True); r.add_argument("--check", action="store_true")
    r.add_argument("--task-dir", help="task directory (default: the target's task)"); r.set_defaults(f=cmd_render)
    r = add("target-env"); r.add_argument("--target", required=True); r.add_argument("--site")
    r.set_defaults(f=cmd_target_env)
    r = add("check-harness"); r.add_argument("--dir", required=True); r.set_defaults(f=cmd_check_harness)
    r = add("provenance"); r.add_argument("--target", required=True); r.add_argument("--harness-dir", required=True)
    r.set_defaults(f=cmd_provenance)
    r = add("pack"); r.add_argument("--harness", required=True)
    r.add_argument("--target", required=True, help="target whose agents image the harness will run in")
    r.set_defaults(f=cmd_pack)
    r = add("run")
    r.add_argument("--target", required=True); r.add_argument("--harness", required=True)
    r.add_argument("--llm", required=True); r.add_argument("--site")
    r.add_argument("--mode", choices=["smoke", "full"], default="full")
    r.add_argument("--verify", choices=["full", "dry"], default=None,
                   help="verifier: full (default for --mode full) or dry CPU preflight (default for --mode smoke)")
    r.add_argument("--budget-hours", type=float, default=None, help="agent budget for --mode full (default 8)")
    r.add_argument("--install-only", action="store_true")
    r.add_argument("--jobs-dir", required=True); r.add_argument("--job-name", required=True)
    r.add_argument("--queue", help="run inside a GPU-queue ticket on this site partition (e.g. front, back)")
    r.add_argument("--print", action="store_true", help="resolve and check, print, do not run")
    r.add_argument("extra", nargs="*", help="extra harbor run arguments (after --)")
    r.set_defaults(f=cmd_run)
    a = p.parse_args()
    if a.cmd == "run" and a.verify is None:
        a.verify = "dry" if a.mode == "smoke" else "full"
    try:
        a.f(a)
    except UsageError as e:
        print(f"usb: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
