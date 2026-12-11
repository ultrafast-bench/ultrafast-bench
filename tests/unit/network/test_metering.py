import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mitmproxy import http
from ultrafast_bench.network.metering import Meter
from ultrafast_bench.network.policy import Denied


class Metering(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"PROVIDER_KEY": "synthetic-upstream-key", "USB_SESSION_TOKEN": "run-token"}))
        self.config = dict(key_env="PROVIDER_KEY", base_url="https://api.example/v1", model="gpt-6.2-sol",
                           api="openai_responses", usage_log=str(self.root / "usage.jsonl"))
        self.meter = Meter(self.config)

    def flow(self, body=None, token="run-token", url="https://api.example/v1/responses"):
        body = dict(model="gpt-6.2-sol", input="prompt stays private", stream=True) if body is None else body
        return SimpleNamespace(request=http.Request.make("POST", url, json.dumps(body).encode(),
                                                         {"Authorization": "Bearer " + token}),
                               response=None, metadata={})

    def finish_stream(self, flow, events, *, complete=True):
        flow.response = http.Response.make(200, headers={"Content-Type": "text/event-stream"})
        self.meter.responseheaders(flow)
        data = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
        if complete:
            data += b"data: [DONE]\n\n"
        output = b"".join(flow.response.stream(data[i:i + 7]) for i in range(0, len(data), 7))
        output += flow.response.stream(b"")
        self.meter.finish(flow, failed=not complete)
        return data, output, json.loads((self.root / "usage.jsonl").read_text().splitlines()[-1])

    def test_response_usage_keeps_reasoning_in_output_without_double_charging(self):
        flow = self.flow()
        self.meter.request(flow)
        self.assertEqual(flow.request.headers["authorization"], "Bearer synthetic-upstream-key")
        usage = dict(input_tokens=100, input_tokens_details=dict(cached_tokens=40), output_tokens=20,
                     output_tokens_details=dict(reasoning_tokens=12))
        data, output, record = self.finish_stream(flow, [dict(type="response.completed", response=dict(usage=usage))])
        self.assertEqual(data, output)
        self.assertTrue(record["usage_complete"])
        self.assertEqual(record["usage"]["reasoning_tokens"], 12)
        self.assertAlmostEqual(record["cost_usd"], 60 * 2e-6 + 40 * 1e-7 + 20 * 1e-5)
        text = (self.root / "usage.jsonl").read_text()
        self.assertNotIn("synthetic-upstream-key", text)
        self.assertNotIn("prompt stays private", text)

    def test_anthropic_cumulative_deltas_and_caches_are_not_added_twice(self):
        self.config["api"] = "anthropic_messages"
        self.meter = Meter(self.config)
        flow = self.flow()
        flow.request.headers.pop("authorization")
        flow.request.headers["x-api-key"] = "run-token"
        self.meter.request(flow)
        self.assertNotIn("authorization", flow.request.headers)
        self.assertEqual(flow.request.headers["x-api-key"], "synthetic-upstream-key")
        events = [dict(type="message_start", message=dict(usage=dict(input_tokens=10, cache_read_input_tokens=20,
                       cache_creation_input_tokens=5, output_tokens=1))),
                  dict(type="message_delta", usage=dict(output_tokens=6)),
                  dict(type="message_delta", usage=dict(output_tokens=9)), dict(type="message_stop")]
        _, _, record = self.finish_stream(flow, events)
        self.assertEqual(record["usage"]["input_tokens"], 35)
        self.assertEqual(record["usage"]["output_tokens"], 9)
        self.assertTrue(record["usage_complete"])
        self.assertIsNone(record["cost_usd"], "No cache-write price must remain unknown")

    def test_anthropic_gateway_preserves_bearer_auth(self):
        self.config["api"] = "anthropic_messages"
        self.meter = Meter(self.config)
        flow = self.flow()
        self.meter.request(flow)
        self.assertEqual(flow.request.headers["authorization"], "Bearer synthetic-upstream-key")
        self.assertNotIn("x-api-key", flow.request.headers)

    def test_chat_stream_requests_usage_and_handles_final_usage_only_chunk(self):
        self.config["api"] = "openai_chat_completions"
        flow = self.flow()
        self.meter.request(flow)
        self.assertEqual(json.loads(flow.request.content)["stream_options"], {"include_usage": True})
        _, _, record = self.finish_stream(flow, [dict(choices=[], usage=dict(prompt_tokens=15, completion_tokens=3))])
        self.assertEqual(record["usage"]["input_tokens"], 15)
        self.assertTrue(record["usage_complete"])

    def test_missing_invalid_or_interrupted_usage_is_never_zero_cost(self):
        cases = [([], True), ([dict(usage={"unexpected": 2})], True),
                 ([dict(usage=dict(input_tokens=10, output_tokens=2))], False),
                 ([dict(usage=dict(input_tokens=-1, output_tokens=2))], True)]
        for events, complete in cases:
            with self.subTest(events=events, complete=complete):
                flow = self.flow()
                self.meter.request(flow)
                _, _, record = self.finish_stream(flow, events, complete=complete)
                self.assertFalse(record["usage_complete"])
                self.assertIsNone(record["cost_usd"])

    def test_wrong_run_token_model_or_origin_never_receives_upstream_key(self):
        for flow in [self.flow(token="other"), self.flow(body=dict(model="other")),
                     self.flow(url="https://other.example/v1/responses")]:
            with self.assertRaises(Denied):
                self.meter.request(flow)
            self.assertNotIn("synthetic-upstream-key", str(flow.request.headers))

    def test_client_host_and_forwarding_headers_cannot_redirect_the_real_key(self):
        flow = self.flow()
        flow.request.headers["Host"] = "other.example"
        flow.request.headers["X-Forwarded-Host"] = "other.example"
        flow.request.headers["X-Original-URL"] = "https://other.example/private"
        self.meter.request(flow)
        self.assertEqual(flow.request.host_header, "api.example")
        self.assertNotIn("X-Forwarded-Host", flow.request.headers)
        self.assertNotIn("X-Original-URL", flow.request.headers)

    def test_echoed_credentials_are_redacted_across_stream_chunks(self):
        flow = self.flow()
        self.meter.request(flow)
        _, output, _ = self.finish_stream(flow, [{"text": "synthetic-upstream-key run-token"}])
        self.assertNotIn(b"synthetic-upstream-key", output)
        self.assertNotIn(b"run-token", output)
        self.assertIn(b"[REDACTED]", output)

    def test_json_response_and_failure_are_recorded_once(self):
        flow = self.flow()
        self.meter.request(flow)
        flow.response = http.Response.make(200, json.dumps(dict(usage=dict(input_tokens=30, output_tokens=5))).encode(),
                                           {"Content-Type": "application/json"})
        self.meter.responseheaders(flow)
        content = flow.response.content
        flow.response.stream(content)
        flow.response.stream(b"")
        self.meter.finish(flow)
        self.meter.finish(flow, failed=True)
        rows = (self.root / "usage.jsonl").read_text().splitlines()
        self.assertEqual(len(rows), 2)
        self.assertFalse(json.loads(rows[0])["usage_complete"])
        self.assertTrue(json.loads(rows[1])["usage_complete"])


if __name__ == "__main__":
    unittest.main()
