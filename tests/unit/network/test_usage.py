import json
from pathlib import Path
import tempfile
import unittest

from ultrafast_bench.network.usage import UsageObserver, read_usage_audit, usage_identity


class UsageTests(unittest.TestCase):
    def test_anthropic_cache_and_cumulative_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audit.jsonl"
            observer = UsageObserver(path, request_id="anthropic", identity="a" * 32,
                                     model="GLM-5.4", stream=True, protocol="anthropic")
            events = [
                {"type": "message_start", "message": {"usage": {"input_tokens": 10,
                 "cache_read_input_tokens": 90, "cache_creation_input_tokens": 5, "output_tokens": 1}}},
                {"type": "message_delta", "usage": {"output_tokens": 30}},
                {"type": "message_delta", "usage": {"output_tokens": 30}},
                {"type": "message_stop"},
            ]
            body = b"".join(("data: " + json.dumps(event) + "\n\n").encode() for event in events)
            self.assertEqual(b"".join(observer(body[i:i+7]) for i in range(0, len(body), 7)), body)
            observer(b"")
            records, coverage, _ = read_usage_audit(path, "a" * 32, set())
            self.assertEqual(records[0]["input_tokens"], 105)
            self.assertEqual(records[0]["output_tokens"], 30)
            self.assertEqual(coverage["observer_errors"], 0)

    def test_anthropic_interrupted_stream_keeps_partial_usage(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audit.jsonl"
            observer = UsageObserver(path, request_id="partial", identity="a" * 32,
                                     model="GLM-5.4", stream=True, protocol="anthropic")
            observer(b'data: {"type":"message_start","message":{"usage":{"input_tokens":10,"output_tokens":1}}}\n\n')
            observer(b"")
            records, coverage, _ = read_usage_audit(path, "a" * 32, set())
            self.assertEqual(records[0]["input_tokens"], 10)
            self.assertEqual(coverage["observer_errors"], 1)

    def test_chunked_sse_repeated_totals_and_private_content(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audit.jsonl"
            observer = UsageObserver(path, request_id="call-1", identity="a" * 32,
                                     model="mimo-v2.6-pro", stream=True)
            usage = {"prompt_tokens": 100, "completion_tokens": 30,
                     "prompt_tokens_details": {"cached_tokens": 80},
                     "completion_tokens_details": {"reasoning_tokens": 20}}
            body = ("data: " + json.dumps({"choices": [{"delta": {"content": "private content"}}]}) + "\r\n\r\n" +
                    ("data: " + json.dumps({"usage": usage}) + "\n\n") * 2 + "data: [DONE]\n\n").encode()
            observer.status = 200
            self.assertEqual(b"".join(observer(body[i:i+3]) for i in range(0, len(body), 3)), body)
            observer(b"")
            observer.finish("late_error")
            records, coverage, completed = read_usage_audit(path, "a" * 32, set())
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["input_tokens"], 100)
            self.assertEqual(records[0]["output_tokens"], 30)
            self.assertEqual(records[0]["reasoning_tokens"], 20)
            self.assertEqual(coverage["requests_without_usage"], 0)
            self.assertNotIn("private content", path.read_text())
            self.assertEqual(read_usage_audit(path, "b" * 32, set())[0], [])
            self.assertEqual(read_usage_audit(path, "a" * 32, completed)[0], [])

    def test_json_and_partial_stream_are_not_silent_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audit.jsonl"
            observer = UsageObserver(path, request_id="done", identity="a" * 32, model="m", stream=False)
            observer(b'{"usage":{"prompt_tokens":5,"completion_tokens":2}}')
            observer(b"")
            UsageObserver(path, request_id="pending", identity="a" * 32, model="m", stream=True)
            records, coverage, completed = read_usage_audit(path, "a" * 32, set())
            self.assertEqual(len(records), 1)
            self.assertEqual(coverage["in_flight_requests"], 1)
            self.assertEqual(coverage["requests_without_usage"], 1)
            self.assertEqual(completed, {"done"})

    def test_bounded_observer_never_changes_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audit.jsonl"
            observer = UsageObserver(path, request_id="large", identity="a" * 32, model="m", stream=True)
            chunk = b"x" * (observer.MAX_EVENT + 1)
            self.assertEqual(observer(chunk), chunk)
            observer(b"")
            self.assertEqual(read_usage_audit(path, "a" * 32, set())[1]["observer_errors"], 1)
        self.assertIsNone(usage_identity("a credential instead of an ID"))


if __name__ == "__main__":
    unittest.main()
