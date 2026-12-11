"""Run an official subscription-backed agent CLI in a fresh, private Modal Sandbox."""
import argparse
import asyncio
from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import shlex
import sys
import time
from uuid import uuid4

from ultrafast_bench.modal import config
from ultrafast_bench.modal import network
from ultrafast_bench.modal import subscription_login as login


APP_NAME = "ultraspeed-subscription-agents"
# The CLI version probe can populate /root/.codex while building the image.
# Modal Volumes require an empty mount target; keep runtime state separate.
CODEX_DIR = "/var/lib/ultraspeed/codex"
NODE_IMAGE = "node:24.14.0-bookworm-slim@sha256:d8e448a56fc63242f70026718378bd4b00f8c82e78d20eefb199224a4d8e33d8"
CLAUDE_HOSTS = ["api.anthropic.com", "claude.ai", "platform.claude.com"]
CHECK_PATH = "/opt/ultraspeed/subscription_check.py"
USAGE_COMMAND = ["python3", "-m", "ultrafast_bench.modal.subscription_usage"]


def image_inputs(agent):
    from ultrafast_bench.cli import load
    paths = {*network.PROXY_FILES, network.POLICY,
             network.ROOT / "src/ultrafast_bench/modal/subscription_check.py", network.ROOT / "src/ultrafast_bench/modal/subscription_usage.py",
             network.ROOT / "scripts/run/codex_stdio.sh"}
    return dict(agent=agent, version=load("harnesses", agent)["version"], base=NODE_IMAGE,
                recipe_sha256=IMAGE_RECIPE_SHA256,
                files={str(p.relative_to(network.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted(paths)})


def checked_images(path, agent):
    manifest = json.loads(Path(path).read_text())
    if manifest.get("inputs") != image_inputs(agent) or any(
            not isinstance(manifest.get(key), str) or not manifest[key].startswith("im-")
            for key in ("agent_image", "proxy_image")):
        raise ValueError("Cached images do not match the current CLI, filter or image recipe")
    return manifest


def build_images(agent, app):
    import modal
    from ultrafast_bench.cli import load
    package, binary = ("@openai/codex", "codex") if agent == "codex" else ("@anthropic-ai/claude-code", "claude")
    spec = shlex.quote(f"{package}@{load('harnesses', agent)['version']}")
    image = (modal.Image.from_registry(NODE_IMAGE, add_python="3.12")
             .apt_install("git", "ripgrep", "ca-certificates")
             .run_commands(f"npm install -g --no-audit --no-fund {spec} && {binary} --version",
                           "git init -q /workspace && mkdir -p /opt/usb-network")
             .add_local_file(Path(__file__).with_name("subscription_check.py"), CHECK_PATH, copy=True))
    for relative in ("src/ultrafast_bench/__init__.py", "src/ultrafast_bench/modal/__init__.py", "src/ultrafast_bench/modal/subscription_usage.py", "src/ultrafast_bench/usage/__init__.py", "src/ultrafast_bench/usage/llm_usage.py", "configs/model-prices.json"):
        image = image.add_local_file(network.ROOT / relative, "/opt/ultraspeed/" + relative, copy=True)
    image = image.env({"PYTHONPATH": "/opt/ultraspeed/src"})
    if agent == "codex":
        image = image.add_local_file(network.ROOT / "scripts/run/codex_stdio.sh",
                                     "/usr/local/bin/usb-codex", copy=True).run_commands("chmod 755 /usr/local/bin/usb-codex")
    return image.build(app=app), network.proxy_image(app)


IMAGE_RECIPE_SHA256 = hashlib.sha256((inspect.getsource(build_images) +
                                      inspect.getsource(network.proxy_image)).encode()).hexdigest()


@contextmanager
def subscription_sandbox(agent, credential, environment, timeout, log_dir=None, images=None):
    import modal
    from modal.stream_type import StreamType
    from ultrafast_bench.cli import load

    if agent == "codex":
        volume = modal.Volume.from_name(credential, environment_name=environment, version=2)
        volume.hydrate()  # Existing Volume only. Its ID also identifies the single writer.
        options = dict(name=f"codex-{volume.object_id}", volumes={CODEX_DIR: volume},
                       env={**network.ENV, "CODEX_HOME": CODEX_DIR})
        routes = network.model_routes(load("llms", "gpt-6-astra-chatgpt")["allow_hosts"], [])
        binary = "usb-codex"
    else:
        secret = modal.Secret.from_name(credential, environment_name=environment,
                                        required_keys=["CLAUDE_CODE_OAUTH_TOKEN"])
        options = dict(secrets=[secret], env=dict(network.ENV))
        routes = network.model_routes(CLAUDE_HOSTS, [])
        binary = "claude"

    # Build without subscription credentials. Runtime egress goes through the source filter.
    app = modal.App.lookup(APP_NAME, environment_name=environment, create_if_missing=True)
    if images is None:
        image, proxy_image = build_images(agent, app)
    else:
        if images.get("inputs") != image_inputs(agent):
            raise ValueError("Cached image inputs changed")
        image, proxy_image = (modal.Image.from_id(images[key]) for key in ("agent_image", "proxy_image"))
    if log_dir is not None:
        image_path = Path(log_dir).with_name(Path(log_dir).name + "-images.json")
        image_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        image_path.write_text(json.dumps(dict(inputs=image_inputs(agent), agent_image=image.object_id,
                                              proxy_image=proxy_image.object_id), indent=2) + "\n")
    limits = config.resources("cpu-smoke")
    limits["timeout"] = timeout
    try:
        box = modal.Sandbox.create("sleep", "infinity", app=app, image=image, runtime="gvisor",
                                   workdir="/workspace", idle_timeout=min(60, timeout),
                                   outbound_cidr_allowlist=[], **limits, **options)
    except modal.exception.AlreadyExistsError as exc:
        if agent != "codex":
            raise
        raise RuntimeError("A Sandbox is already using this Codex login. Wait for it to finish.") from exc
    sidecar = None
    try:
        sidecar = network.attach(box, proxy_image, routes)
        if box.exec("python3", CHECK_PATH, agent, timeout=60,
                    stdout=StreamType.DEVNULL, stderr=StreamType.DEVNULL).wait():
            raise RuntimeError(f"Invalid {agent} subscription. See docs/quickstart.md.")
        if log_dir is not None and box.exec(*USAGE_COMMAND, "snapshot", agent, timeout=30,
                                            stdout=StreamType.DEVNULL, stderr=StreamType.DEVNULL).wait():
            raise RuntimeError("Could not snapshot subscription usage logs")
        yield box, binary
    except Exception as error:
        error.add_note(f"Subscription Sandbox: {box.object_id}")
        raise
    finally:
        try:
            if sidecar is not None and log_dir is not None:
                network.save_audit(sidecar, log_dir, routes)
                try:
                    collected = box.exec(*USAGE_COMMAND, "collect", agent, timeout=30, stderr=StreamType.DEVNULL)
                    if collected.wait():
                        raise RuntimeError("Native usage collection failed")
                    usage = json.loads(collected.stdout.read())
                except Exception as error:
                    usage = dict(basis="subscription_api_equivalent", cost_usd=None, complete=False,
                                 error_type=type(error).__name__)
                (Path(log_dir) / "usage-summary.json").write_text(json.dumps(usage, indent=2) + "\n")
        finally:
            try:
                # v2 also commits on termination, including after a launcher disconnect.
                if agent == "codex" and box.poll() is None and box.exec("sync", CODEX_DIR, timeout=30).wait():
                    raise RuntimeError("Could not confirm the Codex credential Volume commit.")
            finally:
                box.terminate(wait=True)


async def run_cli(box, argv, interactive, stdin):
    process = await box.exec.aio(*argv, pty=interactive, text=False)
    if interactive:
        await process.attach.aio()
    else:
        async def relay(stream, destination):
            async for chunk in stream:
                destination.write(chunk)
                destination.flush()

        async def send_input():
            for offset in range(0, len(stdin), 65536):
                process.stdin.write(stdin[offset:offset + 65536])
                await process.stdin.drain.aio()
            process.stdin.write_eof()
            await process.stdin.drain.aio()

        await asyncio.gather(send_input(), relay(process.stdout, sys.stdout.buffer),
                             relay(process.stderr, sys.stderr.buffer))
    return await process.wait.aio()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--credential", help="Override the resource saved by harbor_modal.sh login")
    p.add_argument("--env", default=config.ENVIRONMENT, help="Modal environment containing the credential")
    p.add_argument("--timeout", type=int, default=config.CPU_TIMEOUT_SECONDS, help="Sandbox lifetime in seconds")
    p.add_argument("--logs-dir", type=Path, default=network.ROOT / ".modal-agent-runs", help="Local network audit directory")
    p.add_argument("agent", choices=["codex", "claude-code"])
    p.add_argument("cli_args", nargs=argparse.REMAINDER, help="Arguments passed unchanged to the official CLI")
    args = p.parse_args()
    if not 1 <= args.timeout <= 86400:
        p.error("--timeout must be between 1 and 86400 seconds")
    try:
        login.require_sdk()
        credential = args.credential or login.default_credential(args.agent, args.env)
    except login.LoginError as error:
        p.error(str(error))
    terminal = sys.stdin.isatty() and sys.stdout.isatty()
    # Print mode can take minutes to produce its first byte, even from a terminal.
    # Modal's interactive attach waits for a terminal greeting before accepting input.
    if args.agent == "claude-code":
        headless = "-p" in args.cli_args or "--print" in args.cli_args or args.cli_args[:2] == ["auth", "status"]
    else:
        headless = args.cli_args[:1] in (["exec"], ["e"]) or args.cli_args[:2] == ["login", "status"]
    interactive = terminal and not headless
    if not interactive and not args.cli_args:
        p.error("Supply a headless CLI command, such as codex exec or claude-code -p")
    stdin = b"" if sys.stdin.isatty() else sys.stdin.buffer.read()
    log_dir = args.logs_dir / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid4().hex[:8])
    with subscription_sandbox(args.agent, credential, args.env, args.timeout, log_dir=log_dir) as (box, binary):
        print(f"Sandbox {box.object_id}", file=sys.stderr, flush=True)
        print(f"Network audit: {log_dir}", file=sys.stderr, flush=True)
        status = asyncio.run(run_cli(box, [binary, *args.cli_args], interactive, stdin))
    return status if status >= 0 else 1


if __name__ == "__main__":
    sys.exit(main())
