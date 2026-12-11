"""Host-side TLS inspection. No credentials, prompts or model responses are logged."""
from __future__ import annotations

import json
import asyncio
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import urljoin, urlsplit, urlunsplit

from mitmproxy import http

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from ultrafast_bench.network.policy import Denied, Policy
from ultrafast_bench.network.public_reader import PublicReader
from ultrafast_bench.network.usage import USAGE_HEADER, UsageObserver, usage_identity
from ultrafast_bench.network.metering import Meter


class Guard:
    def __init__(self):
        config = json.loads(Path(os.environ["USB_NETWORK_CONFIG"]).read_text())
        self.policy = Policy(Path(config["policy"]), config["model_routes"])
        self.audit_path = config["audit"]
        self.usage_path = config.get("usage_audit")
        self.meter = Meter(config["meter"]) if config.get("meter") else None
        self.reader = PublicReader(self.policy.max_public_bytes, config.get("upstream"))

    def audit(self, flow, verdict, reason=""):
        request = flow.request
        parsed = urlsplit(request.url)
        # Model query strings can hold credentials. Public reads never retain request headers.
        url = urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))
        record = dict(time=time.time(), method=request.method, url=url, verdict=verdict, reason=reason,
                      policy_sha256=self.policy.sha256)
        with open(self.audit_path, "a", encoding="utf-8") as log:
            log.write(json.dumps(record, ensure_ascii=False) + "\n")

    def deny(self, flow, reason):
        flow.metadata["denied"] = True
        flow.response = http.Response.make(403, f"USB network policy: {reason}\n".encode(),
                                           {"Content-Type": "text/plain", "Cache-Control": "no-store"})
        self.audit(flow, "deny", reason)

    def http_connect(self, flow):
        try:
            self.policy.connect(flow.request.host, flow.request.port)
        except Denied as exc:
            self.deny(flow, str(exc))
        except Exception:
            self.deny(flow, "policy validation failed")

    async def request(self, flow):
        if flow.request.pretty_url == "http://usb-egress.invalid/health" and flow.request.method == "GET":
            flow.response = http.Response.make(200, self.policy.sha256.encode())
            flow.metadata["health"] = True
            return
        try:
            kind = self.policy.request(flow.request.method, flow.request.url,
                                       flow.request.headers, flow.request.content or b"")
            flow.metadata["kind"] = kind
            if kind == "public":
                # No cookies, bearer tokens, private-repo credentials or client-selected forwarding headers.
                flow.request.headers = http.Headers(host=flow.request.host,
                                                    user_agent="UltraSpeedPublicReference/1.0",
                                                    accept="*/*", accept_encoding="identity")
                status, headers, body = await asyncio.to_thread(self.reader.fetch, flow.request.method, flow.request.url)
                flow.response = http.Response.make(status)
                flow.response.headers = http.Headers([(k.encode("latin-1"), v.encode("latin-1")) for k, v in headers])
                # http.client returns encoded bytes. Preserve them so response.content decodes exactly once.
                flow.response.raw_content = body
                flow.response.headers["content-length"] = str(len(body))
            else:
                identity = usage_identity(flow.request.headers.pop(USAGE_HEADER, None))
                if kind == "model" and self.meter:
                    self.meter.request(flow)
                elif (kind == "model" and self.usage_path
                        and flow.request.method == "POST" and flow.request.path.split("?")[0].endswith(("/chat/completions", "/messages"))):
                    body = json.loads(flow.request.content)
                    model = body.get("model", "")
                    if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9_./:-]{1,128}", model):
                        model = "unknown"
                    flow.metadata["usage_observer"] = UsageObserver(
                        self.usage_path, request_id=flow.id, identity=identity or "unattributed", model=model,
                        stream=body.get("stream") is True,
                        protocol="anthropic" if flow.request.path.split("?")[0].endswith("/messages") else "openai")
                    flow.request.headers["accept-encoding"] = "identity"
                if kind == "research":
                    flow.request.headers["accept-encoding"] = "identity"
                self.audit(flow, "allow", "research arguments checked" if kind == "research" else
                           "model route; native tool configuration preserved")
        except (Denied, ValueError) as exc:
            self.deny(flow, str(exc))
        except OSError:
            self.deny(flow, "public destination or transport unavailable")
        except Exception:
            self.deny(flow, "policy validation failed")

    def responseheaders(self, flow):
        if flow.metadata.get("kind") == "model" and not flow.metadata.get("denied"):
            # Do not buffer a long-running inference stream.
            if self.meter:
                self.meter.responseheaders(flow)
                return
            observer = flow.metadata.get("usage_observer")
            if observer:
                observer.status = flow.response.status_code
                if flow.response.headers.get("content-encoding", "identity") != "identity":
                    observer.problem = "unsupported_content_encoding"
            flow.response.stream = observer or True
        elif flow.metadata.get("kind") in ("public", "research"):
            length = flow.response.headers.get("content-length", "0")
            if length.isdigit() and int(length) > self.policy.max_public_bytes:
                self.deny(flow, "public response too large")
            elif (flow.metadata.get("kind") == "research" and
                  "text/event-stream" in flow.response.headers.get("content-type", "") and
                  flow.response.headers.get("content-encoding", "identity") == "identity"):
                # Check a complete RPC result before any bytes of it reach the harness.
                # A streaming MCP connection may stay open between results.
                pending = bytearray()

                def checked_events(chunk):
                    pending.extend(chunk)
                    if len(pending) > self.policy.max_public_bytes:
                        self.audit(flow, "deny", "research event too large")
                        raise Denied("research event too large")
                    result = []
                    while pending:
                        boundary = re.search(rb"\r?\n\r?\n", pending)
                        if not boundary and chunk:
                            break
                        end = boundary.end() if boundary else len(pending)
                        event = bytes(pending[:end])
                        del pending[:end]
                        try:
                            self.check_research_event(event)
                        except (Denied, ValueError):
                            flow.metadata["denied"] = True
                            self.audit(flow, "deny", "research result rejected")
                            raise
                        result.append(event)
                    return result

                flow.response.stream = checked_events

    def check_research_event(self, event):
        data = b"\n".join(line[5:].lstrip() for line in event.removeprefix(b"\xef\xbb\xbf").splitlines()
                          if line.startswith(b"data:"))
        if data and data != b"[DONE]":
            self.policy.response(data, "application/json")

    def response(self, flow):
        kind = flow.metadata.get("kind")
        if kind == "model" and self.meter and not flow.metadata.get("denied"):
            self.meter.finish(flow)
        if kind not in ("public", "research") or flow.metadata.get("denied"):
            return
        if kind == "research" and flow.response.stream:
            self.audit(flow, "allow", "research events checked before delivery")
            return
        try:
            if kind == "research" and flow.response.status_code in (202, 204) and not flow.response.content:
                # MCP notifications acknowledge with an empty 202/204 response.
                self.audit(flow, "allow", "empty research acknowledgement")
                return
            if 300 <= flow.response.status_code < 400:
                location = flow.response.headers.get("location")
                if location:
                    self.policy.request("GET", urljoin(flow.request.url, location), {}, b"")
                # Redirect bodies and other headers can carry content too; never pass an unchecked body through.
                flow.response = http.Response.make(flow.response.status_code, b"",
                                                    {"Location": location} if location else {})
                self.audit(flow, "allow", "redirect target checked; body removed")
                return
            content = flow.response.content or b""
            content_type = flow.response.headers.get("content-type", "")
            self.policy.response(content, content_type)
            if kind == "research" and "text/event-stream" in content_type:
                # A server may ignore Accept-Encoding. Decode buffered compressed SSE
                # and parse its JSON too, including escaped source markers.
                for event in re.split(rb"\r?\n\r?\n", content):
                    self.check_research_event(event)
            if kind == "public":
                flow.response.headers.pop("set-cookie", None)
            self.audit(flow, "allow", "research result checked" if kind == "research" else
                       "anonymous public text; content checked")
        except (Denied, ValueError) as exc:
            self.deny(flow, str(exc))
        except Exception:
            self.deny(flow, "response validation failed")

    def error(self, flow):
        if self.meter:
            self.meter.finish(flow, failed=True)
        if observer := flow.metadata.get("usage_observer"):
            observer.finish("transport_error")
        if flow.request:
            self.audit(flow, "error", "upstream or transport failure")


addons = [Guard()]
