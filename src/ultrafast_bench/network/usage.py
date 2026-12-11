"""Observe OpenAI/Anthropic usage without changing bytes or retaining generated text."""
import json
import re
import time


USAGE_HEADER = "x-usb-usage-id"


def usage_identity(value):
    return value if isinstance(value, str) and re.fullmatch(r"[a-f0-9]{32}", value) else None


class UsageObserver:
    """One bounded streaming observer per HTTP request; repeated usage chunks replace totals."""

    MAX_EVENT = 1024 * 1024

    def __init__(self, path, *, request_id, identity, model, stream, protocol="openai"):
        self.path = path
        self.base = dict(id=request_id, identity=identity, model=model, timestamp_ms=int(time.time() * 1000))
        self.stream = stream
        self.protocol = protocol
        self.anthropic_usage = {}
        self.message_stopped = False
        self.pending = bytearray()
        self.usage = None
        self.problem = None
        self.done = False
        self.status = None
        self.write(dict(event="start", **self.base))

    def write(self, record):
        with open(self.path, "a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")

    def parse(self, data):
        if self.stream:
            data = b"\n".join(line[5:].lstrip() for line in data.splitlines() if line.startswith(b"data:"))
        if not data or data == b"[DONE]":
            return
        try:
            event = json.loads(data)
        except (ValueError, UnicodeError):
            self.problem = "invalid_json"
            return
        if not isinstance(event, dict):
            return
        if self.protocol == "anthropic":
            if event.get("type") == "message_stop":
                self.message_stopped = True
            u = event.get("message", {}).get("usage") if event.get("type") == "message_start" else event.get("usage")
            if not isinstance(u, dict):
                return
            self.anthropic_usage.update(u)
            u = self.anthropic_usage
            # Anthropic input_tokens excludes read/write cache tokens. Delta output
            # counts are cumulative and replace message_start's output count.
            raw = {"input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens"),
                   "cache_read_tokens": u.get("cache_read_input_tokens", 0),
                   "cache_write_tokens": u.get("cache_creation_input_tokens", 0),
                   "reasoning_tokens": u.get("reasoning_tokens", 0)}
            if any(type(n) is not int or n < 0 for n in raw.values()):
                self.problem = "invalid_usage"
                return
            raw["input_tokens"] += raw["cache_read_tokens"] + raw["cache_write_tokens"]
            if raw["reasoning_tokens"] > raw["output_tokens"]:
                self.problem = "invalid_usage"
                return
            self.usage = raw
        elif isinstance(event.get("usage"), dict):
            u = event["usage"]
            input_details = u.get("prompt_tokens_details") or {}
            output_details = u.get("completion_tokens_details") or {}
            if not isinstance(input_details, dict) or not isinstance(output_details, dict):
                self.problem = "invalid_usage"
                return
            # These are cumulative values for this request, not increments.
            usage = {"input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens"),
                     "cache_read_tokens": input_details.get("cached_tokens", 0), "cache_write_tokens": 0,
                     "reasoning_tokens": output_details.get("reasoning_tokens", 0)}
            if (any(type(n) is not int or n < 0 for n in usage.values())
                    or usage["cache_read_tokens"] > usage["input_tokens"]
                    or usage["reasoning_tokens"] > usage["output_tokens"]):
                self.problem = "invalid_usage"
                return
            self.usage = usage

    def __call__(self, chunk):
        if not self.problem:
            self.pending.extend(chunk)
            if self.stream:
                while (boundary := re.search(rb"\r?\n\r?\n", self.pending)):
                    if boundary.start() > self.MAX_EVENT:
                        self.problem = "event_too_large"
                    elif not self.problem:
                        self.parse(bytes(self.pending[:boundary.start()]))
                    del self.pending[:boundary.end()]
            if len(self.pending) > self.MAX_EVENT:
                self.problem = "event_too_large"
                self.pending.clear()
        if not chunk:
            if self.pending and not self.problem:
                self.parse(bytes(self.pending))
            self.finish()
        return chunk

    def finish(self, problem=None):
        if self.done:
            return
        self.done = True
        if self.protocol == "anthropic" and self.stream and not self.message_stopped:
            self.problem = self.problem or "incomplete_message"
        self.write(dict(event="finish", **self.base, status=self.status, usage=self.usage,
                        problem=problem or self.problem))
        self.pending.clear()


def read_usage_audit(path, identity, excluded):
    """Return completed usage and coverage; never turn a missing response into zero tokens."""
    requests = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get("identity") == identity and row["id"] not in excluded:
                requests[row["id"]] = row
    records = []
    for row in requests.values():
        if row.get("usage"):
            records.append({key: row[key] for key in ("id", "model", "timestamp_ms")} | row["usage"])
    coverage = {"source": "host_proxy_api_usage", "requests": len(requests),
                "requests_with_usage": len(records),
                "requests_without_usage": sum(not r.get("usage") for r in requests.values()),
                "in_flight_requests": sum(r["event"] != "finish" for r in requests.values()),
                "observer_errors": sum(bool(r.get("problem")) for r in requests.values())}
    completed = {r["id"] for r in requests.values() if r["event"] == "finish"}
    return records, coverage, completed
