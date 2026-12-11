"""Deny direct main-container egress; public research uses a trusted Sidecar.

Modal 1.6.4 allows same-Sandbox Sidecar traffic with an empty CIDR allowlist.
The platform still permits its DNS resolver; this is recorded, not hidden.
"""
import hashlib
import json
from pathlib import Path

from ultrafast_bench.network.routes import model_routes


from ultrafast_bench import ROOT
SIDECAR = "usb-egress"
CA_PATH = "/opt/usb-network/ca.pem"
PROXY = f"http://{SIDECAR}:3128"
ENV = {
    "HTTP_PROXY": PROXY, "HTTPS_PROXY": PROXY, "http_proxy": PROXY, "https_proxy": PROXY,
    "ALL_PROXY": "", "all_proxy": "", "NO_PROXY": "localhost,127.0.0.1,::1", "no_proxy": "localhost,127.0.0.1,::1",
    "SSL_CERT_FILE": CA_PATH, "REQUESTS_CA_BUNDLE": CA_PATH, "CURL_CA_BUNDLE": CA_PATH,
    "NODE_EXTRA_CA_CERTS": CA_PATH, "NODE_USE_ENV_PROXY": "1",
}
POLICY = ROOT / "configs/blocklist.yaml"
PROXY_FILES = [ROOT / "src/ultrafast_bench/__init__.py",
               ROOT / "src/ultrafast_bench/network/__init__.py",
               ROOT / "src/ultrafast_bench/usage/__init__.py",
               ROOT / "src/ultrafast_bench/runners/__init__.py"]
PROXY_FILES += [ROOT / "src/ultrafast_bench/network" / name for name in
               ("policy.py", "proxy.py", "usage.py", "public_reader.py", "server.py", "metering.py", "requirements.txt")]
PROXY_FILES += [ROOT / "src/ultrafast_bench/usage/llm_usage.py", ROOT / "src/ultrafast_bench/runners/command_runtime.py", ROOT / "configs/model-prices.json"]
HEALTH = r'''
import sys, time, urllib.request
opener = urllib.request.build_opener(urllib.request.ProxyHandler({'http': sys.argv[1]}))
for attempt in range(80):
    try:
        with opener.open('http://usb-egress.invalid/health', timeout=1) as response:
            if response.read().decode() != sys.argv[2]:
                raise SystemExit('Network policy hash mismatch')
        break
    except OSError:
        time.sleep(0.25)
else:
    raise SystemExit('Mandatory source-filter proxy unavailable')
'''


def policy_hash():
    return hashlib.sha256(POLICY.read_bytes()).hexdigest()


def proxy_image(app):
    import modal
    image = modal.Image.debian_slim(python_version="3.12").pip_install_from_requirements(
        ROOT / "src/ultrafast_bench/network/requirements.txt").env({"PYTHONPATH": "/opt/ultraspeed/src"})
    for path in [POLICY, *PROXY_FILES]:
        image = image.add_local_file(path, "/opt/ultraspeed/" + path.relative_to(ROOT).as_posix(), copy=True)
    # The pinned SDK requires Sidecar images to be built before create().
    return image.build(app=app)


def attach(box, image, routes, *, meter=None, credential=None, token=None, environment=None):
    from modal.stream_type import StreamType
    options = {}
    if meter:
        import modal
        if not credential or not token or not environment:
            raise ValueError("Metered proxy requires an isolated credential and session token")
        options = dict(env={"USB_METER_CONFIG": json.dumps({**meter, "usage_log": "/run/usb-network/usage.jsonl"}),
                            "USB_SESSION_TOKEN": token},
                       secrets=[modal.Secret.from_name(credential, environment_name=environment,
                                                       required_keys=[meter["key_env"]])])
    sidecar = box._experimental_sidecars.create(
        "python", "-m", "ultrafast_bench.network.server", json.dumps(routes), name=SIDECAR, image=image, **options)
    check = sidecar.exec("python", "-S", "-c", HEALTH, "http://127.0.0.1:3128", policy_hash(),
                         timeout=40, stdout=StreamType.DEVNULL, stderr=StreamType.DEVNULL)
    if check.wait():
        raise RuntimeError("Source-filter Sidecar did not become ready")
    bundle = sidecar.filesystem.read_text("/run/usb-network/ca.pem")
    if "-----BEGIN CERTIFICATE-----" not in bundle:
        raise RuntimeError("Source-filter Sidecar returned no public CA bundle")
    # Only the public certificate bundle crosses into the untrusted container.
    box.filesystem.write_text(bundle, CA_PATH)
    check = box.exec("python3", "-S", "-c", HEALTH, PROXY, policy_hash(),
                     timeout=40, stdout=StreamType.DEVNULL, stderr=StreamType.DEVNULL)
    if check.wait():
        raise RuntimeError("Agent cannot reach its mandatory source-filter Sidecar")
    return sidecar


def save_audit(sidecar, directory, routes, *, metered=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False, mode=0o700)
    directory.joinpath("audit.jsonl").write_text(sidecar.filesystem.read_text("/run/usb-network/audit.jsonl"))
    directory.joinpath("blocklist.yaml").write_bytes(POLICY.read_bytes())
    if metered:
        directory.joinpath("usage.jsonl").write_text(sidecar.filesystem.read_text("/run/usb-network/usage.jsonl"))
    files = [*PROXY_FILES, ROOT / "src/ultrafast_bench/network/routes.py", Path(__file__).resolve()]
    manifest = dict(policy_sha256=policy_hash(), model_routes=routes, outbound_cidr_allowlist=[],
                    harness_tool_overrides=False,
                    known_limits=["Modal DNS resolver remains available",
                                  "provider-internal research requires trajectory audit"],
                    implementation={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    directory.joinpath("manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
