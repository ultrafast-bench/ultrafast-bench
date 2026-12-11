"""Real local proxy process and a synthetic provider. No external model or cloud resources."""
import http.client
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from ultrafast_bench.usage.llm_usage import summarize
from ultrafast_bench.network.routes import model_routes


class LiveProxy(unittest.TestCase):
    def test_authentication_streaming_filter_and_usage_through_real_proxy(self):
        captured = []
        class Provider(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                captured.append((self.headers.get("Authorization"), payload))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                events = [dict(type="response.output_text.delta", delta="synthetic-provider-key"),
                          dict(type="response.completed", response=dict(usage=dict(input_tokens=100,
                               input_tokens_details=dict(cached_tokens=30), output_tokens=10)))]
                body = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
                for index in range(0, len(body), 11):
                    self.wfile.write(body[index:index + 11])
                    self.wfile.flush()

        root = Path(__file__).resolve().parents[3]
        with tempfile.TemporaryDirectory() as temporary:
            state = Path(temporary)
            server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
            base = f"http://127.0.0.1:{server.server_port}/v1"
            with socket.socket() as socket_:
                socket_.bind(("127.0.0.1", 0))
                port = socket_.getsockname()[1]
            config = dict(policy=str(root / "configs/blocklist.yaml"), model_routes=model_routes([], [base]),
                          audit=str(state / "audit.jsonl"), meter=dict(key_env="FIXTURE_PROVIDER_KEY", base_url=base,
                          model="gpt-6.2-sol", api="openai_responses", usage_log=str(state / "usage.jsonl")))
            (state / "config.json").write_text(json.dumps(config))
            environment = {**os.environ, "PYTHONPATH": str(root / "src"), "USB_NETWORK_CONFIG": str(state / "config.json"),
                           "FIXTURE_PROVIDER_KEY": "synthetic-provider-key", "USB_SESSION_TOKEN": "fixture-run-token"}
            proxy = subprocess.Popen([str(Path(sys.executable).with_name("mitmdump")), "-q", "--listen-host", "127.0.0.1",
                                      "--listen-port", str(port), "--set", f"confdir={state / 'ca'}", "--set", "connection_strategy=lazy",
                                      "-s", str(root / "src/ultrafast_bench/network/proxy.py")], env=environment,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                def request(method, url, body=None, token="fixture-run-token"):
                    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=5)) as connection:
                        connection.request(method, url, body=body, headers={"Authorization": "Bearer " + token,
                                                                           "Content-Type": "application/json"})
                        response = connection.getresponse()
                        return response.status, response.read()

                deadline = time.monotonic() + 12
                while True:
                    self.assertIsNone(proxy.poll(), "Proxy exited before readiness")
                    try:
                        if request("GET", "http://usb-egress.invalid/health")[0] == 200:
                            break
                    except OSError:
                        pass
                    if time.monotonic() > deadline:
                        self.fail("Proxy readiness timed out")
                    time.sleep(0.05)
                payload = json.dumps(dict(model="gpt-6.2-sol", input="private synthetic prompt", stream=True))
                status, body = request("POST", base + "/responses", payload)
                self.assertEqual(status, 200)
                self.assertNotIn(b"synthetic-provider-key", body)
                self.assertIn(b"[REDACTED]", body)
                self.assertEqual(captured[0][0], "Bearer synthetic-provider-key")
                self.assertEqual(request("POST", base + "/responses", payload, token="wrong")[0], 403)
                self.assertEqual(request("GET", "https://github.com/sgl-project/sgl-nvidia-mega")[0], 403)
                self.assertEqual(len(captured), 1)
                records = [json.loads(line) for line in (state / "usage.jsonl").read_text().splitlines()]
                report = summarize(records)
                self.assertTrue(report["complete"])
                self.assertEqual(report["requests"], 1)
                self.assertEqual(report["input_tokens"], 100)
                for path in (state / "usage.jsonl", state / "audit.jsonl"):
                    text = path.read_text()
                    self.assertNotIn("synthetic-provider-key", text)
                    self.assertNotIn("private synthetic prompt", text)
            finally:
                proxy.terminate()
                try:
                    proxy.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proxy.kill()
                    proxy.wait()


if __name__ == "__main__":
    unittest.main()
