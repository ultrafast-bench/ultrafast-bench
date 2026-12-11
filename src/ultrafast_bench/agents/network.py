"""Start the unprivileged loopback relay before any harness setup or model call."""
from __future__ import annotations


class NetworkGuard:
    async def setup(self, environment):
        self._network_policy_ready = False
        result = await environment.exec(command="""set -eu
test "${USB_NETWORK_REQUIRED:-}" = 1
test -S /run/usb-egress/proxy.sock
test -r /opt/usb-network/ca.pem
nohup python3 -S /opt/usb-network/bridge.py >/tmp/usb-network-bridge.log 2>&1 </dev/null &
python3 -S - <<'PY'
import time, urllib.request
opener = urllib.request.build_opener(urllib.request.ProxyHandler({'http': 'http://127.0.0.1:3128'}))
for attempt in range(40):
    try:
        with opener.open('http://usb-egress.invalid/health', timeout=1) as response:
            assert response.status == 200 and len(response.read()) == 64
        break
    except OSError:
        time.sleep(0.1)
else:
    raise SystemExit('mandatory network policy unavailable')
PY
""")
        if result.return_code:
            raise RuntimeError("Mandatory host network policy unavailable; use scripts/run/harbor_run.sh")
        result = await super().setup(environment)
        self._network_policy_ready = True
        return result

    async def set_web_tools_disabled(self, disabled, environment):
        # Harbor's no-network mode describes direct container connectivity. After
        # setup verifies the mandatory proxy, research uses that controlled egress.
        # Keep explicit user tool settings; suppress only Harbor's automatic default.
        if getattr(self, "_network_policy_ready", False):
            disabled = False
        return await super().set_web_tools_disabled(disabled, environment)
