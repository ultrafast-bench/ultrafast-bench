"""Exercise live-addon hooks, including failures which must never become passthrough."""
import importlib
import gzip
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mitmproxy import http


class ProxyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(__file__).resolve().parents[3]
        config = Path(self.temp) / "config.json"
        config.write_text(json.dumps({"policy": str(root / "configs/blocklist.yaml"), "model_routes": [],
                                      "audit": str(Path(self.temp) / "audit.jsonl")}))
        self.enterContext(patch.dict(os.environ, {"USB_NETWORK_CONFIG": str(config)}))
        module = importlib.import_module("ultrafast_bench.network.proxy")
        self.guard = module.Guard()
        self.fetch = self.enterContext(patch.object(self.guard.reader, "fetch", return_value=
                                      (200, [("Content-Type", "text/plain")], b"generic kernel tutorial")))

    def flow(self, url="https://docs.python.org/", headers=()):
        return SimpleNamespace(request=http.Request.make("GET", url, headers=headers), metadata={}, response=None)

    async def test_public_auth_and_forwarding_headers_never_reach_upstream(self):
        flow = self.flow(headers={"Authorization": "Bearer TEST_SECRET", "Cookie": "private=1",
                                  "X-Forwarded-Host": "private.example"})
        await self.guard.request(flow)
        self.assertEqual(flow.metadata["kind"], "public")
        self.assertEqual(set(k.lower() for k in flow.request.headers),
                         {"host", "user-agent", "accept", "accept-encoding"})
        self.fetch.assert_called_once_with("GET", "https://docs.python.org/")

    async def test_response_is_checked_before_delivery(self):
        flow = self.flow()
        await self.guard.request(flow)
        flow.response = http.Response.make(200, b"sgl-nvidia-mega implementation", {"Content-Type": "text/html"})
        self.guard.responseheaders(flow)
        self.assertFalse(flow.response.stream)
        self.guard.response(flow)
        self.assertEqual(flow.response.status_code, 403)

    async def test_usage_meter_preserves_native_payload_and_strips_only_local_identity(self):
        from ultrafast_bench.network.run import model_routes
        from ultrafast_bench.network.policy import Policy
        from ultrafast_bench.network.usage import read_usage_audit
        root = Path(__file__).resolve().parents[3]
        self.guard.policy = Policy(root / "configs/blocklist.yaml", model_routes([], ["https://token-plan-cn.xiaomimimo.com/v1"]))
        self.guard.usage_path = str(Path(self.temp) / "usage.jsonl")
        body = json.dumps({"model": "mimo-v2.6-pro", "stream": True,
                           "messages": [{"role": "user", "content": "private prompt"}],
                           "tools": [{"type": "function", "function": {"name": "bash"}}]}).encode()
        flow = self.flow()
        flow.id = "call-1"
        flow.request = http.Request.make("POST", "https://token-plan-cn.xiaomimimo.com/v1/chat/completions", body,
                                         {"Authorization": "Bearer secret-fixture", "x-usb-usage-id": "a" * 32})
        await self.guard.request(flow)
        self.assertEqual(flow.request.content, body)
        self.assertEqual(flow.request.headers["Authorization"], "Bearer secret-fixture")
        self.assertNotIn("x-usb-usage-id", flow.request.headers)
        flow.response = http.Response.make(200, b"", {"content-type": "text/event-stream"})
        self.guard.responseheaders(flow)
        chunk = b'data: {"usage":{"prompt_tokens":8,"completion_tokens":4}}\n\n'
        self.assertEqual(flow.response.stream(chunk), chunk)
        flow.response.stream(b"")
        self.guard.response(flow)
        path = Path(self.guard.usage_path)
        self.assertEqual(read_usage_audit(path, "a" * 32, set())[0][0]["input_tokens"], 8)
        for private in ["private prompt", "secret-fixture", "Authorization"]:
            self.assertNotIn(private, path.read_text())

    async def test_redirect_target_reenters_policy(self):
        flow = self.flow()
        await self.guard.request(flow)
        destination = "https://github.com/sgl-project/sgl-nvidia-mega"
        flow.response = http.Response.make(302, b"", {"Location": destination})
        self.guard.response(flow)
        self.assertEqual(flow.response.status_code, 403)
        redirected = self.flow(destination)
        await self.guard.request(redirected)
        self.assertEqual(redirected.response.status_code, 403)

    async def test_redirects_cannot_deliver_unchecked_bodies_or_private_targets(self):
        for destination, status in [("https://new-site.example/page", 302), ("https://10.0.0.1/", 403)]:
            flow = self.flow()
            await self.guard.request(flow)
            flow.response = http.Response.make(302, b"sgl-nvidia-mega implementation", {"Location": destination})
            self.guard.response(flow)
            self.assertEqual(flow.response.status_code, status)
            self.assertNotIn(b"sgl-nvidia-mega implementation", flow.response.content)

    async def test_new_repository_is_allowed_but_answer_content_is_still_blocked(self):
        flow = self.flow("https://raw.githubusercontent.com/new-owner/public-fork/main/kernel.cu")
        self.fetch.return_value = (200, [("Content-Type", "text/plain")], b"sgl-nvidia-mega implementation")
        await self.guard.request(flow)
        self.assertEqual(flow.response.status_code, 200)
        self.guard.response(flow)
        self.assertEqual(flow.response.status_code, 403)

    async def test_content_encoding_does_not_hide_answer_markers(self):
        flow = self.flow("https://new-site.example/tutorial")
        encoded = gzip.compress(b"sgl-nvidia-mega implementation")
        self.fetch.return_value = (200, [("Content-Type", "text/plain"), ("Content-Encoding", "gzip")], encoded)
        await self.guard.request(flow)
        self.assertEqual(flow.response.raw_content, encoded)
        self.guard.response(flow)
        self.assertEqual(flow.response.status_code, 403)

    async def test_unexpected_policy_exception_is_deny_not_passthrough(self):
        flow = self.flow()
        with patch.object(self.guard.policy, "request", side_effect=RuntimeError("broken validator")):
            await self.guard.request(flow)
        self.assertEqual(flow.response.status_code, 403)

    async def test_dns_failure_is_deny_not_an_unpinned_fallback(self):
        self.fetch.side_effect = OSError("DNS unavailable")
        flow = self.flow()
        await self.guard.request(flow)
        self.assertEqual(flow.response.status_code, 403)

    async def test_native_research_result_is_checked_before_delivery(self):
        for body, initial, status in [(b'{"result":"public Triton tutorial"}', 200, 200),
                                      (b'{"result":"sgl-nvidia-mega source"}', 200, 403),
                                      (b"", 202, 202)]:
            flow = self.flow()
            flow.metadata["kind"] = "research"
            flow.response = http.Response.make(initial, body, {"Content-Type": "application/json"} if body else {})
            self.guard.responseheaders(flow)
            self.guard.response(flow)
            self.assertEqual(flow.response.status_code, status)

    async def test_research_sse_never_emits_partial_forbidden_results(self):
        from ultrafast_bench.network.policy import Denied
        flow = self.flow()
        flow.metadata["kind"] = "research"
        flow.response = http.Response.make(200, b"", {"Content-Type": "text/event-stream"})
        self.guard.responseheaders(flow)
        check = flow.response.stream
        good = b'data: {"result":"Triton tutorial"}\n\n'
        self.assertEqual(check(good[:12]), [])
        self.assertEqual(check(good[12:]), [good])
        self.assertEqual(check(b'data: {"result":"sgl-nvidia-'), [])
        with self.assertRaises(Denied):
            check(b'mega"}\n\n')

    async def test_compressed_research_sse_cannot_hide_json_escapes(self):
        flow = self.flow()
        flow.metadata["kind"] = "research"
        flow.response = http.Response.make(200)
        flow.response.headers = http.Headers(content_type="text/event-stream", content_encoding="gzip")
        flow.response.raw_content = gzip.compress(b'data: {"result":"\\u0073gl-nvidia-mega"}\n\n')
        self.guard.responseheaders(flow)
        self.assertFalse(flow.response.stream)
        self.guard.response(flow)
        self.assertEqual(flow.response.status_code, 403)


if __name__ == "__main__":
    unittest.main()
