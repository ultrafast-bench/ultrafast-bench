"""Run the shared source filter inside a trusted, isolated Modal Sidecar."""
import json
import os
from pathlib import Path
import sys

import certifi
from mitmproxy.certs import CertStore


STATE = Path("/run/usb-network")


def main():
    os.umask(0o077)
    STATE.mkdir(parents=True, exist_ok=True)
    ca = STATE / "private-ca"
    ca.mkdir(exist_ok=True)
    CertStore.from_store(str(ca), "mitmproxy", 2048)
    (STATE / "ca.pem").write_bytes(Path(certifi.where()).read_bytes() + (ca / "mitmproxy-ca-cert.pem").read_bytes())
    (STATE / "audit.jsonl").touch()
    config = STATE / "config.json"
    config.write_text(json.dumps(dict(policy="/opt/ultraspeed/configs/blocklist.yaml",
                                     model_routes=json.loads(sys.argv[1]), audit=str(STATE / "audit.jsonl"),
                                     meter=json.loads(os.environ.get("USB_METER_CONFIG", "null")))))
    os.environ["USB_NETWORK_CONFIG"] = str(config)
    os.execvp("mitmdump", ["mitmdump", "-q", "--listen-host", "0.0.0.0", "--listen-port", "3128",
                          "--set", f"confdir={ca}", "--set", "connection_strategy=lazy",
                          "--set", "body_size_limit=32m", "--set", "rawtcp=false", "--set", "websocket=false",
                          "--set", "upstream_cert=false", "-s", "/opt/ultraspeed/src/ultrafast_bench/network/proxy.py"])


if __name__ == "__main__":
    main()
