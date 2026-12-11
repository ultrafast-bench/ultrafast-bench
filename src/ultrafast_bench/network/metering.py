"""Trusted-side API authentication and usage accounting. Never record request/response bodies."""
import json
import os
from pathlib import Path
import re
import secrets
import time
from urllib.parse import urlsplit
from uuid import uuid4

from ultrafast_bench.runners.command_runtime import Redactor
from ultrafast_bench.usage.llm_usage import normalize, price
from ultrafast_bench.network.policy import Denied


class UsageStream:
    def __init__(self, api, event_stream):
        self.api, self.event_stream = api, event_stream
        self.pending = b""
        self.raw_usage = {}
        self.complete = False
        self.invalid = False

    def event(self, value):
        if not isinstance(value, dict):
            return
        kind = value.get("type")
        if kind in ("error", "response.failed", "response.incomplete") or value.get("error"):
            self.invalid = True
        body = value.get("response") or value.get("message") or value
        usage = body.get("usage") if isinstance(body, dict) else None
        if kind == "message_delta":
            usage = value.get("usage")
        if isinstance(usage, dict) and usage:
            self.raw_usage.update(usage)
        if kind in ("response.completed", "message_stop"):
            self.complete = True

    def feed(self, chunk, final=False):
        self.pending += chunk
        if len(self.pending) > 2 << 20:
            self.invalid = True
            self.pending = b""
        if self.event_stream:
            while match := re.search(rb"\r?\n\r?\n", self.pending):
                block, self.pending = self.pending[:match.start()], self.pending[match.end():]
                data = b"\n".join(line[5:].lstrip() for line in block.splitlines() if line.startswith(b"data:"))
                if data == b"[DONE]":
                    self.complete = True
                elif data:
                    try:
                        self.event(json.loads(data))
                    except (ValueError, TypeError):
                        self.invalid = True
        elif final and self.pending:
            try:
                self.event(json.loads(self.pending))
                self.complete = True
            except (ValueError, TypeError):
                self.invalid = True
            self.pending = b""


class Meter:
    def __init__(self, config):
        self.config = config
        self.key = os.environ[config["key_env"]]
        self.token = os.environ["USB_SESSION_TOKEN"]
        if not self.key or not self.token or not all(33 <= ord(char) <= 126 for char in self.key + self.token):
            raise ValueError("Metering requires both upstream and session credentials")
        self.path = Path(config["usage_log"])
        self.path.touch(mode=0o600)

    def request(self, flow):
        request = flow.request
        api_key_header = self.config["api"] == "anthropic_messages" and "x-api-key" in request.headers
        token = request.headers.get("x-api-key") or request.headers.get("authorization", "").removeprefix("Bearer ")
        if not secrets.compare_digest(token, self.token):
            raise Denied("invalid run credential")
        url = urlsplit(request.url)
        base = urlsplit(self.config["base_url"])
        if (url.scheme, url.hostname, url.port) != (base.scheme, base.hostname, base.port):
            raise Denied("model credential cannot be forwarded to another origin")
        request.host_header = base.netloc
        for name in list(request.headers):
            if name.lower().startswith("x-forwarded-") or name.lower() in (
                    "forwarded", "x-original-url", "x-rewrite-url", "x-host", "x-original-host", "proxy-authorization"):
                request.headers.pop(name, None)
        is_inference = request.method == "POST" and not url.path.endswith("/count_tokens")
        if is_inference:
            body = json.loads(request.content)
            if body.get("model") != self.config["model"]:
                raise Denied("model differs from the selected profile")
            if self.config["api"] == "openai_chat_completions" and body.get("stream"):
                body["stream_options"] = {**body.get("stream_options", {}), "include_usage": True}
                request.content = json.dumps(body).encode()
            flow.metadata["meter"] = dict(id=uuid4().hex, time=time.time(), model=self.config["model"])
            with self.path.open("a") as output:
                output.write(json.dumps({**flow.metadata["meter"], "usage_complete": False, "phase": "started"}) + "\n")
                output.flush()
                os.fsync(output.fileno())
        request.headers.pop("authorization", None)
        request.headers.pop("x-api-key", None)
        # Anthropic-compatible gateways may use Bearer auth; preserve the CLI's scheme.
        if api_key_header:
            request.headers["x-api-key"] = self.key
        else:
            request.headers["authorization"] = "Bearer " + self.key
        request.headers["accept-encoding"] = "identity"

    def responseheaders(self, flow):
        # Sanitize headers and preserve streaming. Only small usage events are retained.
        for name, value in list(flow.response.headers.items()):
            flow.response.headers[name] = value.replace(self.key, "[REDACTED]").replace(self.token, "[REDACTED]")
        collector = UsageStream(self.config["api"], "text/event-stream" in flow.response.headers.get("content-type", ""))
        redact = Redactor([self.key, self.token])
        flow.metadata["usage_stream"] = collector

        def stream(chunk):
            collector.feed(chunk, final=not chunk)
            return redact.feed(chunk, final=not chunk)

        if flow.response.headers.get("content-encoding", "identity") == "identity":
            flow.response.stream = stream
            flow.response.headers.pop("content-length", None)
        else:
            # Decode compressed replies before exact credential scanning and accounting.
            flow.response.stream = False

    def finish(self, flow, failed=False):
        record = flow.metadata.get("meter")
        collector = flow.metadata.get("usage_stream")
        if flow.response is not None and not flow.response.stream:
            content = flow.response.content or b""
            if collector:
                collector.feed(content, final=True)
            redactor = Redactor([self.key, self.token])
            flow.response.content = redactor.feed(content, final=True)
        if not record or record.get("finished"):
            return
        record["finished"] = True
        usage = None
        try:
            raw = collector.raw_usage if collector else {}
            has_input = "input_tokens" in raw or "prompt_tokens" in raw
            has_output = "output_tokens" in raw or "completion_tokens" in raw
            if has_input and has_output:
                usage = normalize(collector.raw_usage, self.config["api"])
        except (ValueError, TypeError, AttributeError):
            collector.invalid = True
        complete = bool(usage is not None and collector.complete and not collector.invalid and not failed
                        and flow.response is not None and 200 <= flow.response.status_code < 300)
        record.update(phase="finished", status=flow.response.status_code if flow.response else None, usage=usage, usage_complete=complete,
                      elapsed_seconds=time.time() - record["time"], cost_usd=None)
        if complete:
            record.update(price(record["model"], usage))
        with self.path.open("a") as output:
            output.write(json.dumps(record) + "\n")
