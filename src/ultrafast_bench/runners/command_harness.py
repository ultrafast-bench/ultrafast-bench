"""Shared command-harness profile contract for Harbor and Modal."""
import json
from pathlib import PurePosixPath
import re


AGENT = "ultrafast_bench.agents.command:Command"
VARIABLE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def specification(profile):
    if profile.get("agent") != AGENT:
        raise ValueError("This entry point requires a command harness profile")
    for key in ("version", "check", "run"):
        if not isinstance(profile.get(key), str) or not profile[key].strip():
            raise ValueError(f"Command harness needs a nonempty {key}")
    if profile.get("source", "image") not in ("image", "npm", "dir"):
        raise ValueError("Command harness source must be image, npm, or dir")
    required = profile.get("env", [])
    if not isinstance(required, list) or any(not isinstance(k, str) or not VARIABLE.fullmatch(k) for k in required):
        raise ValueError("Command harness env must list variable names, without values")
    install = profile.get("install", [])
    if not isinstance(install, list) or any(not isinstance(s, str) or not s.strip() for s in install):
        raise ValueError("install must be a list of build commands")
    if type(profile.get("tty", False)) is not bool:
        raise ValueError("tty must be boolean")
    codes = profile.get("quota_exit_codes", [])
    if not isinstance(codes, list) or any(type(n) is not int or not 1 <= n <= 255 or n in (124, 127) for n in codes):
        raise ValueError("quota_exit_codes must contain explicit nonzero CLI exit codes")
    if codes and not profile.get("resume"):
        raise ValueError("quota_exit_codes requires a resume command")
    if "resume" in profile and (not isinstance(profile["resume"], str) or not profile["resume"].strip()):
        raise ValueError("resume must be a nonempty command")
    states = []
    directories = profile.get("state_dirs", [])
    if not isinstance(directories, list):
        raise ValueError("state_dirs must be a list")
    for directory in directories:
        if not isinstance(directory, str):
            raise ValueError("state_dirs must list absolute paths or ~/ paths")
        path = PurePosixPath(directory.replace("~/", "/root/", 1) if directory.startswith("~/") else directory)
        if not path.is_absolute() or ".." in path.parts or str(path) in ("/", "/root", "/workspace", "/task", "/opt"):
            raise ValueError("state_dirs must name dedicated absolute state directories")
        if any(path == protected or protected in path.parents for protected in map(PurePosixPath,
               ("/proc", "/sys", "/dev", "/opt/usb-network", "/opt/usb-command"))):
            raise ValueError("state_dirs may not cover system or launcher paths")
        if any(path == old or path in old.parents or old in path.parents for old in states):
            raise ValueError("state_dirs may not overlap")
        states.append(path)
    return dict(run=profile["run"], resume=profile.get("resume"), tty=profile.get("tty", False),
                required_env=required, quota_exit_codes=codes, state_dirs=list(map(str, states)))


def environment(profile):
    """Command profiles use env for required names and agent_env for configured values."""
    return profile.get("agent_env", {}) if profile.get("agent") == AGENT else profile.get("env", {})


def encoded(profile):
    return json.dumps(specification(profile), separators=(",", ":"))
