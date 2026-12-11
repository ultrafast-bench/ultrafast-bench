"""Own a per-run proxy, immutable policy mounts and audit files outside the agent.

This is the mandatory last step of harbor_run.sh. It never edits an image or
Harbor's installed package. The verifier receives no socket or proxy overlay.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import secrets
from pathlib import Path
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
import threading
import time
import urllib.request
from uuid import uuid4

from ultrafast_bench.network.bridge import relay
from ultrafast_bench.network.policy import Policy
from ultrafast_bench.network.routes import model_routes
from ultrafast_bench.usage.llm_usage import summarize

from ultrafast_bench import ROOT
CLIENT = "/opt/usb-network"
PROXY = "http://127.0.0.1:3128"
NETWORK_ENV = {
    "HTTP_PROXY": PROXY, "HTTPS_PROXY": PROXY, "http_proxy": PROXY, "https_proxy": PROXY,
    "ALL_PROXY": "", "all_proxy": "", "NO_PROXY": "localhost,127.0.0.1,::1", "no_proxy": "localhost,127.0.0.1,::1",
    "SSL_CERT_FILE": f"{CLIENT}/ca.pem", "REQUESTS_CA_BUNDLE": f"{CLIENT}/ca.pem",
    "CURL_CA_BUNDLE": f"{CLIENT}/ca.pem", "NODE_EXTRA_CA_CERTS": f"{CLIENT}/ca.pem",
    "NODE_USE_ENV_PROXY": "1", "USB_NETWORK_REQUIRED": "1",
}


def read_args(args):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--jobs-dir", required=True)
    parser.add_argument("--job-name")
    parser.add_argument("--allow-agent-host", action="append", default=[])
    parser.add_argument("--base-url", action="append", default=[])
    parser.add_argument("--agent-kwarg", "--ak", action="append", default=[])
    parser.add_argument("--agent-env", action="append", default=[])
    parser.add_argument("--agent", "-a", default="")
    options, _ = parser.parse_known_args(args)
    # A config or user compose overlay could replace the isolation boundary or agent identity.
    blocked = {"--extra-docker-compose", "--mounts", "--mounts-json", "--config", "-c",
               "--environment-kwarg", "--ek", "--environment", "-e", "--task-path", "-p"}
    if any(arg.split("=", 1)[0] in blocked for arg in args):
        raise ValueError("network policy owns environment, mounts and compose; use a reviewed target profile")
    allowed_agents = {"oracle", "ultrafast_bench.agents.preinstalled:ClaudeCode", "ultrafast_bench.agents.preinstalled:Codex",
                      "ultrafast_bench.agents.preinstalled:KimiCode", "ultrafast_bench.agents.ark_clis:DeepSeekHarness",
                      "ultrafast_bench.agents.long_run:KimiCode", "ultrafast_bench.agents.long_run:DeepSeekHarness",
                      "ultrafast_bench.agents.long_run:ZCode",
                      "ultrafast_bench.agents.long_run:Codex",
                      "ultrafast_bench.agents.ark_clis:ZCode",
                      "ultrafast_bench.agents.command:Command"}
    if options.agent not in allowed_agents:
        raise ValueError("agent requires a reviewed network guard integration")
    for kwarg in options.agent_kwarg:
        if kwarg.startswith("endpoint_url="):
            options.base_url.append(kwarg.split("=", 1)[1])
    return options


class NetworkRuntime:
    def __init__(self, directory, routes, upstream=None, meter=None):
        self.directory = Path(directory)
        self.routes, self.upstream = routes, upstream
        self.meter = meter
        self.token = secrets.token_urlsafe(32)
        self.stack = contextlib.ExitStack()
        self.process = None

    def __enter__(self):
        try:
            self.start()
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def start(self):
        from mitmproxy.certs import CertStore
        import certifi
        self.directory.mkdir(parents=True, exist_ok=False, mode=0o700)
        self.client_dir = self.directory / "client"
        self.client_dir.mkdir(mode=0o755)
        # Unix socket paths have a 108-byte limit. Keep the socket in a short private /tmp directory.
        import tempfile
        self.socket_dir = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="usb-egress-")))
        self.socket_dir.chmod(0o755)
        self.ca_dir = self.directory / "private-ca"
        self.ca_dir.mkdir(mode=0o700)
        CertStore.from_store(str(self.ca_dir), "mitmproxy", 2048)
        (self.client_dir / "ca.pem").write_bytes(Path(certifi.where()).read_bytes() +
                                                (self.ca_dir / "mitmproxy-ca-cert.pem").read_bytes())
        shutil.copyfile(ROOT / "src/ultrafast_bench/network/bridge.py", self.client_dir / "bridge.py")
        self.policy_path = self.directory / "blocklist.yaml"
        shutil.copyfile(ROOT / "configs/blocklist.yaml", self.policy_path)
        self.policy = Policy(self.policy_path, self.routes)
        self.usage_path = self.directory / "model-usage.jsonl"
        config = dict(policy=str(self.policy_path), model_routes=self.routes, usage_audit=str(self.usage_path),
                      audit=str(self.directory / "audit.jsonl"), upstream=self.upstream)
        if self.meter:
            config["meter"] = {**self.meter, "usage_log": str(self.directory / "usage.jsonl")}
        config_path = self.directory / "config.json"
        config_path.write_text(json.dumps(config, indent=2))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        command = [str(Path(sys.executable).with_name("mitmdump")), "-q", "--listen-host", "127.0.0.1",
                   "--listen-port", str(self.port), "--set", f"confdir={self.ca_dir}",
                   "--set", "connection_strategy=lazy", "--set", "body_size_limit=32m",
                   "--set", "rawtcp=false", "--set", "websocket=false", "--set", "upstream_cert=false",
                   "-s", str(ROOT / "src/ultrafast_bench/network/proxy.py")]
        if self.upstream:
            command += ["--mode", "upstream:" + self.upstream]
        self.log = self.stack.enter_context(open(self.directory / "proxy.log", "w"))
        child_env = {**os.environ, "USB_NETWORK_CONFIG": str(config_path)}
        if self.meter:
            child_env["USB_SESSION_TOKEN"] = self.token
        self.process = subprocess.Popen(command, env=child_env, stdout=self.log, stderr=self.log)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": f"http://127.0.0.1:{self.port}"}))
        deadline = time.monotonic() + 20
        while True:
            if self.process.poll() is not None:
                raise RuntimeError(f"network proxy failed; see {self.directory / 'proxy.log'}")
            try:
                with opener.open("http://usb-egress.invalid/health", timeout=1) as response:
                    if response.read().decode() == self.policy.sha256:
                        break
            except OSError:
                pass
            if time.monotonic() >= deadline:
                raise RuntimeError("network proxy readiness failed")
            time.sleep(0.1)
        port = self.port
        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                try:
                    with socket.create_connection(("127.0.0.1", port)) as upstream:
                        relay(self.request, upstream)
                except OSError:
                    pass
        class Server(socketserver.ThreadingUnixStreamServer):
            daemon_threads = True
        self.server = Server(str(self.socket_dir / "proxy.sock"), Handler)
        (self.socket_dir / "proxy.sock").chmod(0o666)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.stack.callback(self.server.server_close)
        self.stack.callback(self.server.shutdown)
        mounts = [(self.client_dir, CLIENT), (self.socket_dir, "/run/usb-egress")]
        self.overlay = self.directory / "agent-compose.json"
        self.overlay.write_text(json.dumps({"services": {"main": {
            "network_mode": "none", "cap_drop": ["NET_RAW", "NET_ADMIN"],
            "security_opt": ["no-new-privileges:true"], "environment": NETWORK_ENV,
            "volumes": [{"type": "bind", "source": str(source), "target": target, "read_only": True,
                         "bind": {"create_host_path": False}} for source, target in mounts],
        }}}, indent=2))
        files = [ROOT / "src/ultrafast_bench/network" / name for name in
                 ("policy.py", "proxy.py", "usage.py", "public_reader.py", "run.py", "routes.py", "metering.py", "bridge.py", "requirements.txt")]
        files += [ROOT / "src/ultrafast_bench/agents" / name for name in
                  ("network.py", "preinstalled.py", "ark_clis.py", "long_run.py",
                   "rate_limit.py", "template.py", "usage.py", "command.py")]
        files += [ROOT / "src/ultrafast_bench/usage/llm_usage.py", ROOT / "src/ultrafast_bench/runners/command_harness.py",
                  ROOT / "src/ultrafast_bench/runners/command_runtime.py", ROOT / "configs/model-prices.json"]
        manifest = dict(policy_sha256=self.policy.sha256, model_routes=self.routes, network_mode="none",
                        harness_tool_overrides=False,
                        provider_internal_research="not independently enforced; requires trajectory audit",
                        implementation={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
        (self.directory / "manifest.json").write_text(json.dumps(manifest, indent=2))

    def __exit__(self, *exc):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.stack.close()
        # Only the public CA and its hash are useful for reproduction, never retain a signing key.
        if hasattr(self, "ca_dir"):
            shutil.rmtree(self.ca_dir, ignore_errors=True)


def main():
    args = sys.argv[1:]
    options = read_args(args)
    task = Path(os.environ["USB_TASK"])
    import yaml
    main_service = yaml.safe_load((task / "environment/docker-compose.yaml").read_text())["services"]["main"]
    if (main_service.get("network_mode") != "none" or
            not {"NET_RAW", "NET_ADMIN"}.issubset(main_service.get("cap_drop", []))):
        raise SystemExit("Task compose lacks mandatory isolation; rebuild it with ufb render-compose")
    hosts = list(options.allow_agent_host)
    if not options.base_url and not hosts:
        if options.agent.endswith(":ClaudeCode"):
            hosts = ["api.anthropic.com"]
        elif options.agent.endswith(":Codex"):
            hosts = ["chatgpt.com", "auth.openai.com", "api.openai.com"]
        elif options.agent.endswith((":DeepSeekHarness", ":KimiCode", ":ZCode")):
            options.base_url = ["https://ark.cn-beijing.volces.com/api/plan/v3",
                                "https://ark.cn-beijing.volces.com/api/plan"]
    routes = model_routes(hosts, options.base_url, options.agent)
    directory = Path(options.jobs_dir).resolve() / "network" / uuid4().hex
    upstream = os.environ.get("USB_EGRESS_UPSTREAM") or os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    command = [os.environ["HARBOR"], "run", "-p", str(task), "-e", "docker", *args]
    child = None
    def stop(signum, frame):
        if child and child.poll() is None:
            child.send_signal(signum)
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    meter = (json.loads(os.environ.get("USB_MODEL_METER", "null"))
             if options.agent == "ultrafast_bench.agents.command:Command" else None)
    if meter and not options.job_name:
        raise ValueError("Metered command runs require --job-name")
    with NetworkRuntime(directory, routes, upstream, meter=meter) as runtime:
        command += ["--extra-docker-compose", str(runtime.overlay)]
        # Harbor's per-exec agent env takes precedence over compose env; force both to the same values.
        for key, value in NETWORK_ENV.items():
            command += ["--agent-env", f"{key}={value}"]
        print(f"Network policy {runtime.policy.sha256}; audit {directory / 'audit.jsonl'}", flush=True)
        child_env = dict(os.environ)
        if meter:
            key = child_env[meter["key_env"]]
            # The proxy owns the upstream key; Harbor and the agent receive a per-run token.
            child_env = {name: runtime.token if value == key else value for name, value in child_env.items()}
        child = subprocess.Popen(command, env=child_env)
        try:
            while child.poll() is None:
                if runtime.process.poll() is not None:
                    child.terminate()
                    raise RuntimeError("network proxy exited; Harbor stopped (fail closed)")
                time.sleep(0.5)
            return child.returncode
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            usage_path = directory / "usage.jsonl"
            if meter and usage_path.exists():
                usage = summarize(json.loads(line) for line in usage_path.read_text().splitlines())
                (directory / "usage-summary.json").write_text(json.dumps(usage, indent=2) + "\n")
                results = list((Path(options.jobs_dir) / options.job_name).glob("*/result.json"))
                if len(results) == 1:
                    path = results[0]
                    result = json.loads(path.read_text())
                    result["llm_usage"] = usage
                    if isinstance(result.get("agent_result"), dict):
                        result["agent_result"]["cost_usd"] = usage["cost_usd"]
                    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
