# Host Network Policy Proxy (`src/ultrafast_bench/network/`)

Every agent container runs with `network_mode: none` (`cap_drop: [NET_RAW, NET_ADMIN]`). All outbound traffic from the agent passes through a host-side TLS policy proxy over a mounted Unix domain socket (`http://127.0.0.1:3128` inside the container).

## What it enforces

1. **Model API allowlist**: only explicitly configured inference/model routes for the selected LLM profile are forwarded; API keys stay on the host or inside agent-only env and are never written to logs or exposed to the verifier.
2. **Public documentation & web access**: anonymous public reads are allowed subject to `configs/blocklist.yaml`, which blocks known DeepSeek low-latency megakernel answer repositories in URLs, redirects, and response bodies.
3. **Audit trail**: every trial writes `<jobs-dir>/network/<id>/` with the policy snapshot, `manifest.json`, `proxy.log`, and `audit.jsonl`.

## Host setup

Install the proxy dependencies in a dedicated host virtualenv (no image rebuild required):

```bash
uv venv --python python3 .network-venv
uv pip install --python .network-venv/bin/python -r src/ultrafast_bench/network/requirements.txt
```

Set `USB_NETWORK_PY` if you install the dependencies in another Python environment, and `USB_EGRESS_UPSTREAM` if your host requires an upstream HTTP proxy (defaults to `HTTPS_PROXY`).
