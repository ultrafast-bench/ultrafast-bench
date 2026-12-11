"""Check subscription identity inside the private Sandbox. Only the exit status is exported."""
import json
import os
from pathlib import Path
import subprocess
import sys


def valid_codex_auth(auth):
    if not isinstance(auth, dict):
        return False
    tokens = auth.get("tokens") or {}
    if auth.get("auth_mode", "chatgpt") != "chatgpt" or auth.get("OPENAI_API_KEY"):
        return False
    return isinstance(tokens, dict) and all(isinstance(tokens.get(k), str) and tokens[k].strip()
                                           for k in ("access_token", "refresh_token"))


def codex_subscription():
    path = Path(os.environ["CODEX_HOME"]) / "auth.json"
    if not valid_codex_auth(json.loads(path.read_text())):
        return False
    path.chmod(0o600)
    status = subprocess.run(["codex", "login", "status"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return status.returncode == 0 and b"chatgpt" in status.stdout.lower()


def claude_subscription():
    if not os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
        return False
    if any(os.environ.get(k) for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL")):
        return False
    raw = subprocess.check_output(["claude", "auth", "status", "--json"], stderr=subprocess.DEVNULL)
    status = json.loads(raw)
    return (status.get("loggedIn") and status.get("authMethod") == "oauth_token"
            and status.get("apiProvider") == "firstParty")


if __name__ == "__main__":
    checks = {"codex": codex_subscription, "claude-code": claude_subscription}
    try:
        valid = checks[sys.argv[1]]()
    except (OSError, ValueError, KeyError, AttributeError, subprocess.SubprocessError):
        valid = False
    sys.exit(0 if valid else 1)
