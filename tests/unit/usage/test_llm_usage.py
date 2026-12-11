import json
from pathlib import Path
import tempfile
import unittest
from ultrafast_bench.usage.llm_usage import codex_records, normalize, price, summarize
from ultrafast_bench.modal import subscription_usage
from unittest.mock import patch
import io
import sys


class Usage(unittest.TestCase):
    def test_anthropic_reported_thinking_is_part_of_output(self):
        usage = normalize(dict(input_tokens=2, cache_creation_input_tokens=10, output_tokens=9,
                               output_tokens_details=dict(thinking_tokens=5)), "anthropic_messages")
        self.assertEqual(usage["input_tokens"], 12)
        self.assertEqual(usage["output_tokens"], 9)
        self.assertEqual(usage["reasoning_tokens"], 5)

    def test_openrouter_snapshot_is_scoped_to_its_model_and_unknown_cache_ttl_stays_unknown(self):
        usage = normalize(dict(input_tokens=300000, output_tokens=4), "anthropic_messages")
        self.assertAlmostEqual(price("anthropic/claude-opus-5.5", usage)["cost_usd"], 1.20008)
        self.assertIsNone(price("claude-opus-5-5", usage)["cost_usd"])
        usage["cache_write_tokens"] = 1
        self.assertIsNone(price("anthropic/claude-opus-5.5", usage)["cost_usd"])

    def test_unfinished_request_retains_unknown_usage_after_a_proxy_crash(self):
        record = dict(id="one", usage_complete=False, phase="started")
        report = summarize([record])
        self.assertEqual(report["requests"], 1)
        self.assertEqual(report["missing_usage"], 1)
        self.assertIsNone(report["cost_usd"])

    def test_subscription_snapshot_counts_only_new_log_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sessions = root / "sessions"
            sessions.mkdir()
            path = sessions / "rollout.jsonl"
            event = dict(payload=dict(type="token_count", info=dict(last_token_usage=dict(input_tokens=50, output_tokens=5))))
            path.write_text(json.dumps(event) + "\n")
            with patch.dict("os.environ", {"CODEX_HOME": str(root)}), \
                    patch.object(subscription_usage, "SNAPSHOT", root / "offsets.json"):
                with patch.object(sys, "argv", ["usage", "snapshot", "codex"]):
                    subscription_usage.main()
                with path.open("a") as log:
                    log.write(json.dumps(dict(type="turn_context", payload=dict(model="gpt-6.2-sol"))) + "\n")
                    log.write(json.dumps(event) + "\n")
                with patch.object(sys, "argv", ["usage", "collect", "codex"]), \
                        patch.object(sys, "stdout", io.StringIO()) as output:
                    subscription_usage.main()
                    report = json.loads(output.getvalue())
                self.assertEqual(report["requests"], 1)
                self.assertEqual(report["input_tokens"], 50)
                self.assertEqual(report["basis"], "subscription_api_equivalent")

    def test_long_context_threshold_is_applied_per_request(self):
        records = []
        for count in (272000, 272001):
            usage = normalize(dict(input_tokens=count, output_tokens=100), "openai_responses")
            records.append(dict(usage=usage, usage_complete=True, **price("gpt-6.2-sol", usage)))
        self.assertEqual([r["price_tier"] for r in records], ["standard", "long"])
        self.assertAlmostEqual(summarize(records)["cost_usd"], 272000 * 2e-6 + 100 * 1e-5 + 272001 * 4e-6 + 100 * 1.5e-5)

    def test_unknown_model_and_missing_usage_keep_total_unknown(self):
        usage = normalize(dict(input_tokens=10, output_tokens=1), "openai_responses")
        record = dict(usage=usage, usage_complete=True, **price("new-model", usage))
        report = summarize([record, dict(usage=None, usage_complete=False, cost_usd=None)])
        self.assertIsNone(report["cost_usd"])
        self.assertEqual((report["missing_prices"], report["missing_usage"]), (1, 1))

    def test_codex_repeated_total_does_not_count_the_same_request_twice(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rollout.jsonl"
            rows = []
            for total in (100, 100, 200):
                rows.append(dict(payload=dict(type="token_count", info=dict(total_token_usage={"input_tokens": total},
                            last_token_usage=dict(input_tokens=100, cached_input_tokens=20, output_tokens=10)))))
            path.write_text("\n".join(map(json.dumps, rows)))
            records = list(codex_records([path], "gpt-6.2-sol"))
        self.assertEqual(len(records), 2)
        self.assertEqual(summarize(records)["input_tokens"], 200)


if __name__ == "__main__":
    unittest.main()
