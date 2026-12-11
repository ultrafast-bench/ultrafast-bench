"""Authorize locally and create the Modal credential resource automatically."""
import argparse
import getpass
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from uuid import uuid4

from ultrafast_bench.modal import config
from ultrafast_bench.modal.subscription_check import valid_codex_auth


STATE_DIR = Path(__file__).resolve().parents[3] / ".modal-agent-logins"


class LoginError(RuntimeError):
    """A diagnostic that contains no credential material."""


def require_sdk():
    try:
        installed = importlib.metadata.version("modal")
    except importlib.metadata.PackageNotFoundError:
        installed = None
    if installed != config.SDK_VERSION:
        raise LoginError(f"Please use Modal SDK {config.SDK_VERSION}.")


def active_profile():
    result = subprocess.run([sys.executable, "-m", "modal", "profile", "current"],
                            capture_output=True, text=True)
    if result.returncode or not result.stdout.strip():
        raise LoginError("Unable to read Modal profile; please run `python -m modal setup` first.")
    return result.stdout.strip()


def reference_path(agent, profile, environment):
    context = hashlib.sha256(json.dumps([profile, environment]).encode()).hexdigest()[:16]
    return STATE_DIR / context / f"{agent}.json"


def save_reference(agent, profile, environment, credential):
    path = reference_path(agent, profile, environment)
    STATE_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix("." + uuid4().hex + ".tmp")
    try:
        with open(temporary, "x", opener=lambda name, flags: os.open(name, flags, 0o600)) as output:
            json.dump(dict(agent=agent, profile=profile, environment=environment, credential=credential), output)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def default_credential(agent, environment):
    profile = active_profile()
    path = reference_path(agent, profile, environment)
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        command = f"api --llm {agent.removeprefix('api-')}" if agent.startswith("api-") else agent
        raise LoginError(f"No prepared {agent} login found. Run `bash scripts/run/harbor_modal.sh login --env {environment} {command}` first.") from None
    if (not isinstance(record, dict) or
            (record.get("agent"), record.get("profile"), record.get("environment")) != (agent, profile, environment) or
            not isinstance(record.get("credential"), str) or not record["credential"]):
        raise LoginError("Local login resource record does not match; please re-run the login command.")
    return record["credential"]


def codex_login(device_auth=False):
    binary = shutil.which("codex")
    if not binary:
        raise LoginError("Official Codex CLI not found on this host; run the login command on a trusted machine with Codex installed.")
    with tempfile.TemporaryDirectory(prefix="ufb-codex-login-") as directory:
        environment = {**os.environ, "CODEX_HOME": directory}
        environment.pop("OPENAI_API_KEY", None)
        environment.pop("CODEX_API_KEY", None)
        command = [binary, "-c", 'cli_auth_credentials_store="file"', "login"]
        if device_auth:
            command.append("--device-auth")
        # Authorization stays in the user's terminal; its output is not recorded.
        if subprocess.run(command, env=environment).returncode:
            raise LoginError("Codex authorization did not complete; no Modal login resource was created.")
        try:
            material = Path(directory, "auth.json").read_bytes()
            valid = valid_codex_auth(json.loads(material))
        except (OSError, ValueError):
            valid = False
        if not valid:
            raise LoginError("Codex did not produce a ChatGPT auth state containing a refresh token.")
        return material


def claude_login(token_stdin=False):
    if token_stdin:
        token = sys.stdin.read().strip()
    elif os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
        token = os.environ["CLAUDE_CODE_OAUTH_TOKEN"].strip()
    else:
        binary = shutil.which("claude")
        if not binary:
            raise LoginError("Official Claude Code CLI not found on this host; run the login command on a trusted machine with Claude Code installed.")
        if not sys.stdin.isatty():
            raise LoginError("Initial Claude authorization requires an interactive terminal; pass an existing token via --token-stdin or environment variable.")
        with tempfile.TemporaryDirectory(prefix="ufb-claude-login-") as directory:
            environment = {**os.environ, "CLAUDE_CONFIG_DIR": directory}
            for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL"):
                environment.pop(name, None)
            if subprocess.run([binary, "setup-token"], env=environment).returncode:
                raise LoginError("Claude authorization did not complete; no Modal login resource was created.")
        # setup-token prints its result but does not save it. No parsing of CLI UI output.
        token = getpass.getpass("Paste the newly generated Claude OAuth token (not echoed): ").strip()
    if not token or any(character.isspace() for character in token):
        raise LoginError("Claude token is empty or contains whitespace.")
    return token


def provision(agent, environment, profile, material, credential=None):
    import modal
    credential = credential or f"ufb-{agent}-login-{uuid4().hex[:16]}"
    manager = modal.Volume.objects if agent == "codex" else modal.Secret.objects
    created = False
    try:
        if agent == "codex":
            manager.create(credential, environment_name=environment, version=2, allow_existing=False)
            created = True
            volume = modal.Volume.from_name(credential, environment_name=environment, version=2)
            with io.BytesIO(material) as source, volume.batch_upload(force=False) as upload:
                upload.put_file(source, "/auth.json", mode=0o600)
        else:
            values = material if isinstance(material, dict) else {"CLAUDE_CODE_OAUTH_TOKEN": material}
            manager.create(credential, values,
                           environment_name=environment, allow_existing=False)
            created = True
        # Publish only after upload succeeds. Re-login leaves earlier resources intact.
        save_reference(agent, profile, environment, credential)
    except BaseException as error:
        if created:
            try:
                manager.delete(credential, environment_name=environment)
            except Exception:
                raise LoginError(f"Provisioning failed; newly created resource {credential} could not be cleaned up—please inspect it.") from None
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise
        # SDK errors may contain request data. Never render their message or traceback.
        raise LoginError(f"Failed to provision login resource ({type(error).__name__}); existing login records were left unchanged.") from None
    return credential


def api_login(llm, token_stdin=False):
    from ultrafast_bench.runners.command_harness import VARIABLE
    from ultrafast_bench.cli import llm_env, load, UsageError
    try:
        profile = load("llms", llm)
    except UsageError:
        raise LoginError("Specified model profile not found.") from None
    name = profile.get("api_key_env", "")
    if not VARIABLE.fullmatch(name):
        raise LoginError("Model profile does not define a valid api_key_env.")
    if token_stdin:
        value = sys.stdin.read().strip()
    else:
        try:
            source = llm_env(profile)
        except UsageError:
            raise LoginError("Unable to read model profile env_file or key_file; check its path.") from None
        value = (source.get(name) or os.environ.get(name, "")).strip()
        if not value and sys.stdin.isatty():
            value = getpass.getpass(f"Enter {name} (not echoed): ").strip()
        elif not value:
            raise LoginError(f"Provide the API key via the {name} env var, profile credential file, interactive terminal, or --token-stdin.")
    if not value or any(c.isspace() for c in value):
        raise LoginError("API key is empty or contains whitespace.")
    return {name: value}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agent", choices=["codex", "claude-code", "api"])
    parser.add_argument("--llm", help="Model profile for API key preparation")
    parser.add_argument("--env", default=config.ENVIRONMENT)
    parser.add_argument("--credential", help="Optional name for a new resource; existing resources are never overwritten")
    parser.add_argument("--device-auth", action="store_true", help="Use Codex device authorization on a remote machine")
    parser.add_argument("--token-stdin", action="store_true", help="Read an existing Claude OAuth token from stdin")
    args = parser.parse_args()
    if args.device_auth and args.agent != "codex":
        parser.error("--device-auth applies only to Codex.")
    if args.token_stdin and args.agent not in ("claude-code", "api"):
        parser.error("--token-stdin applies only to Claude Code or API key.")
    if (args.agent == "api") != bool(args.llm):
        parser.error("`login api` requires --llm; subscription logins do not take --llm.")
    try:
        require_sdk()
        profile = active_profile()
        import modal
        try:
            modal.Environment.from_name(args.env).hydrate()
        except Exception:
            raise LoginError(f"Unable to access Modal environment {args.env}; check Modal login and environment name.") from None
        if args.agent == "api":
            material = api_login(args.llm, args.token_stdin)
        else:
            material = codex_login(args.device_auth) if args.agent == "codex" else claude_login(args.token_stdin)
        reference = f"api-{args.llm}" if args.agent == "api" else args.agent
        credential = provision(reference, args.env, profile, material, args.credential)
    except LoginError as error:
        print(str(error), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Authorization canceled.", file=sys.stderr)
        return 130
    print(f"Prepared {args.agent}: profile={profile}, env={args.env}, resource={credential}.")
    action = "run" if args.agent == "api" else "agent"
    print(f"Subsequent `{action}` commands will pick up this resource automatically; no Sandbox or GPU was started.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
