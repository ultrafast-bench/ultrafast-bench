"""Plan or run a private CPU command harness with a credential-holding, metered Sidecar."""
import argparse
import asyncio
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys
import time
from uuid import uuid4

from ultrafast_bench.modal import config
from ultrafast_bench.modal import network
from ultrafast_bench.modal import subscription_login as login
from ultrafast_bench.modal.subscription_agent import NODE_IMAGE, run_cli
from ultrafast_bench.runners.command_harness import environment as harness_environment, specification
from ultrafast_bench.runners.harness_image import directory, install_commands, version_check
from ultrafast_bench.usage.llm_usage import summarize
from ultrafast_bench.cli import expand, llm_env, load, redact_url, tree_sha256, unresolved, UsageError


def resolve(harness_name, llm_name):
    harness, llm = load("harnesses", harness_name), load("llms", llm_name)
    specification(harness)
    if llm["api"] not in harness["apis"] or not llm.get("api_key_env"):
        raise ValueError("Choose a compatible API-key model profile; use agent for subscription login")
    source = llm_env(llm)
    model = expand(llm["model"], source).split("/", 1)[-1]
    base = expand(llm.get("base_url", ""), source)
    if not model or unresolved(model) or not base or unresolved(base):
        raise ValueError("Resolve model and base_url variables before running")
    routes = network.model_routes(llm.get("allow_hosts", []) + harness.get("allow_hosts", []), [base])
    meter = dict(model=model, base_url=base, api=llm["api"], key_env=llm["api_key_env"])
    return harness, llm, meter, routes


def runtime_env(harness, llm, meter, token):
    pair = llm.get("harness", {}).get(harness["name"], {})
    values = {**harness_environment(harness), **llm.get("agent_env", {}), **pair.get("env", {})}
    source = llm_env(llm)
    key = source.get(meter["key_env"]) or os.environ.get(meter["key_env"])
    values = {name: expand(value, {**source, meter["key_env"]: token}) for name, value in values.items()}
    if key:
        values = {name: value.replace(key, token) for name, value in values.items()}
    values[meter["key_env"]] = token
    required = specification(harness)["required_env"]
    for name in required:
        if name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
            values[name] = token
        if not values.get(name) or unresolved(values[name]):
            raise ValueError(f"Required variable {name} has no profile mapping")
    return {**values, **network.ENV, "UFB_MODEL": meter["model"], "UFB_MODEL_URL": meter["base_url"]}


def image_for(harness, base_image):
    import modal
    image = (modal.Image.from_registry(base_image, add_python="3.12")
             .apt_install("git", "ripgrep", "ca-certificates")
             .run_commands("mkdir -p /workspace /opt/usb-network /opt/usb-command && git init -q /workspace")
             .dockerfile_commands("ENV PATH=/opt/harness/bin:${PATH}"))
    source = directory(harness)
    if source:
        image = image.add_local_dir(source, "/opt/harness", copy=True)
    image = image.add_local_file(network.ROOT / "scripts/run/codex_stdio.sh", "/usr/local/bin/usb-codex", copy=True)
    image = image.add_local_file(network.ROOT / "src/ultrafast_bench/runners/command_runtime.py", "/opt/usb-command/runtime.py", copy=True)
    return image.run_commands("chmod 755 /usr/local/bin/usb-codex", *install_commands(harness), version_check(harness))


@contextmanager
def sandbox(harness, llm, meter, routes, credential, environment, timeout, base_image, audit_dir, metadata=None):
    import modal
    token = secrets.token_urlsafe(32)
    env = runtime_env(harness, llm, meter, token)
    # Resolve the named Secret before building images or allocating a Sandbox. Its value stays remote.
    modal.Secret.from_name(credential, environment_name=environment, required_keys=[meter["key_env"]]).hydrate()
    app = modal.App.lookup("ultraspeed-command-agents", environment_name=environment, create_if_missing=True)
    proxy_image = network.proxy_image(app)
    image = image_for(harness, base_image)
    volumes = {}
    for path in specification(harness)["state_dirs"]:
        identity = hashlib.sha256((harness["name"] + "\0" + path).encode()).hexdigest()[:24]
        volumes[path] = modal.Volume.from_name("ufb-command-state-" + identity, environment_name=environment,
                                              version=2, create_if_missing=True)
    options = {}
    if volumes:
        options["name"] = "command-state-" + hashlib.sha256(harness["name"].encode()).hexdigest()[:24]
        options["volumes"] = volumes
    limits = {**config.resources("cpu-smoke"), "timeout": timeout}
    box = modal.Sandbox.create("sleep", "infinity", app=app, image=image, runtime="gvisor", workdir="/workspace",
                               outbound_cidr_allowlist=[], env=env, idle_timeout=min(timeout, 60), **limits, **options)
    sidecar = None
    try:
        if metadata is not None:
            metadata.update(sandbox_id=box.object_id, agent_image_id=image.object_id,
                            proxy_image_id=proxy_image.object_id)
        sidecar = network.attach(box, proxy_image, routes, meter=meter, credential=credential,
                                 token=token, environment=environment)
        yield box
    finally:
        try:
            if sidecar is not None:
                network.save_audit(sidecar, audit_dir, routes, metered=True)
        finally:
            try:
                if volumes and box.poll() is None and box.exec("sync", *volumes, timeout=30).wait():
                    raise RuntimeError("Could not confirm state Volume commit")
            finally:
                box.terminate(wait=True)


def execute(args, harness, llm, meter, routes):
    login.require_sdk()
    credential = args.credential or login.default_credential("api-" + args.llm, args.env)
    prompt = args.prompt_file.read_text()
    run_dir = args.logs_dir / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid4().hex[:8])
    run_dir.mkdir(parents=True, mode=0o700)
    status = 127
    started = time.monotonic()
    report = dict(harness=args.harness, llm=args.llm, environment=args.env, passed=False, cleanup_verified=False,
                  base_image=args.image,
                  profile_sha256={profile["_file"]: hashlib.sha256((network.ROOT / profile["_file"]).read_bytes()).hexdigest()
                                  for profile in (harness, llm)},
                  resources={**config.resources("cpu-smoke"), "timeout": args.timeout},
                  cpu_runtime_upper_usd=args.timeout * config.per_second("cpu-smoke"),
                  cloud_build_cost_included=False)
    source = directory(harness)
    if source:
        count, digest = tree_sha256(str(source))
        report["harness_source"] = dict(files=count, sha256=digest)
    try:
        with sandbox(harness, llm, meter, routes, credential, args.env, args.timeout, args.image,
                     run_dir / "network", metadata=report) as box:
            spec = specification(harness)
            spec["required_env"] = sorted(set(spec["required_env"]) | {meter["key_env"]})
            box.filesystem.write_text(json.dumps(spec), "/opt/usb-command/spec.json")
            box.filesystem.write_text(prompt, "/opt/usb-command/prompt.txt")
            command = ["python3", "/opt/usb-command/runtime.py", "--spec", "/opt/usb-command/spec.json",
                       "--prompt", "/opt/usb-command/prompt.txt", "--workdir", "/workspace", "--logs", "/tmp/usb-command-logs",
                       "--budget", str(args.budget_seconds), "--max-wait", str(args.max_wait_seconds)]
            status = asyncio.run(run_cli(box, command, False, b""))
            for filename in ("execution.json", "command.log"):
                (run_dir / filename).write_text(box.filesystem.read_text("/tmp/usb-command-logs/" + filename))
        report["cleanup_verified"] = True
        report["passed"] = status == 0
    except Exception as error:
        # Raw cloud errors can include request data. Retain only the exception type.
        report["error_type"] = type(error).__name__
        print(f"Command run failed ({type(error).__name__}); inspect {run_dir / 'result.json'}", file=sys.stderr)
    finally:
        report.update(exit_code=status, elapsed_seconds=time.monotonic() - started)
        usage = run_dir / "network/usage.jsonl"
        records = [json.loads(line) for line in usage.read_text().splitlines()] if usage.exists() else []
        report["llm_usage"] = summarize(records)
        (run_dir / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Run report: {run_dir / 'result.json'}", file=sys.stderr)
    return status if report["passed"] else (status or 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", required=True)
    parser.add_argument("--llm", required=True)
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--env", default=config.ENVIRONMENT)
    parser.add_argument("--credential", help="Optional named API Secret; defaults to login api's saved resource")
    parser.add_argument("--image", default=NODE_IMAGE, help="Base image for the separate harness layer")
    parser.add_argument("--budget-seconds", type=int, default=300)
    parser.add_argument("--max-wait-seconds", type=int, default=0)
    parser.add_argument("--logs-dir", type=Path, default=network.ROOT / ".modal-agent-runs")
    parser.add_argument("--execute", action="store_true", help="Create a CPU Sandbox; default only prints the plan")
    args = parser.parse_args()
    args.timeout = args.budget_seconds + args.max_wait_seconds + 120
    if args.budget_seconds <= 0 or args.max_wait_seconds < 0 or args.timeout > 86400:
        parser.error("Positive agent budget plus bounded waiting and 120s setup must fit within 24 hours")
    try:
        harness, llm, meter, routes = resolve(args.harness, args.llm)
        runtime_env(harness, llm, meter, "plan-only-placeholder")
        if args.execute:
            if not args.prompt_file or not args.prompt_file.is_file():
                parser.error("--execute needs --prompt-file")
            return execute(args, harness, llm, meter, routes)
    except (ValueError, UsageError, login.LoginError) as error:
        parser.error(str(error))
    print(json.dumps(dict(mode="plan", harness=args.harness, llm=args.llm, model=meter["model"],
                          endpoint=redact_url(meter["base_url"]), api=meter["api"], gpu=None,
                          timeout_seconds=args.timeout, cpu_runtime_upper_usd=args.timeout * config.per_second("cpu-smoke"),
                          build_cost_included=False, credential_location="trusted Sidecar only",
                          policy_sha256=network.policy_hash(), direct_egress=False), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
