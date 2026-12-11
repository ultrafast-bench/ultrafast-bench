"""Pure policy decisions, shared by the live proxy and adversarial tests."""
from __future__ import annotations

import hashlib
import base64
import html
import ipaddress
import json
import re
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlsplit

import yaml


class Denied(ValueError):
    pass


def canonical_host(host):
    return host.rstrip(".").lower().encode("idna").decode("ascii")


def public_address(address):
    """Public fetches must never become a route into the host or its private network."""
    ip = ipaddress.ip_address(address)
    if not ip.is_global or ip.is_multicast or ip.is_reserved or "%" in address:
        raise Denied("destination is not a public IP address")
    if isinstance(ip, ipaddress.IPv6Address):
        embedded = ip.ipv4_mapped or ip.sixtofour
        if embedded:
            public_address(str(embedded))
        if ip.teredo:
            for embedded in ip.teredo:
                public_address(str(embedded))
        if ip in ipaddress.ip_network("64:ff9b::/96"):
            public_address(str(ipaddress.IPv4Address(int(ip) & 0xffffffff)))
    return str(ip)


def public_host(host):
    host = canonical_host(host)
    try:
        ipaddress.ip_address(host)
    except ValueError:
        if ("." not in host or host.endswith((".localhost", ".local", ".internal")) or
                len(host) > 253 or any(not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", part)
                                      for part in host.split("."))):
            raise Denied("invalid or local destination name")
    else:
        public_address(host)
    return host


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise Denied("duplicate JSON key")
        result[key] = value
    return result


def normalized_url(url):
    value = url
    for _ in range(8):
        decoded = unquote(value)
        if decoded == value:
            break
        value = decoded
    else:
        raise Denied("excessive URL encoding")
    if any(ord(c) < 32 for c in value) or "\\" in value:
        raise Denied("ambiguous URL")
    parsed = urlsplit(value)
    if not parsed.hostname or parsed.username or parsed.password or parsed.fragment:
        raise Denied("invalid destination or embedded credentials")
    if any(part in (".", "..") for part in parsed.path.split("/")):
        raise Denied("path traversal")
    return parsed


class Policy:
    def __init__(self, path: Path, model_routes=()):
        raw = path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        data = yaml.safe_load(raw)
        if not isinstance(data, dict) or data.get("version") != 2 or not data.get("deny"):
            raise ValueError("missing or unsupported network policy")
        if "public_hosts" in data or "public_repositories" in data:
            raise ValueError("source allowlists are not part of the deny-only policy")
        self.denied = [(entry["id"], re.compile(pattern, re.I))
                       for entry in data["deny"] for pattern in entry["patterns"]]
        self.max_public_bytes = int(data["max_public_bytes"])
        self.model_routes = list(model_routes)
        self.model_hosts = {canonical_host(route["host"]) for route in self.model_routes}

    def check_text(self, text):
        for _ in range(8):
            decoded = html.unescape(unquote(text))
            if decoded == text:
                break
            text = decoded
        for name, pattern in self.denied:
            if pattern.search(text):
                raise Denied(name)

    def connect(self, host, port):
        host = canonical_host(host)
        if any(canonical_host(r["host"]) == host and r["port"] == port for r in self.model_routes):
            return
        if port != 443:
            raise Denied("public references require HTTPS port 443")
        public_host(host)

    def request(self, method, url, headers, content):
        parsed = normalized_url(url)
        host, path = canonical_host(parsed.hostname), parsed.path
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if headers.get("upgrade") or method.upper() == "CONNECT":
            raise Denied("tunnels and protocol upgrades are not permitted")
        for route in self.model_routes:
            if (host, port, parsed.scheme) != (canonical_host(route["host"]), route["port"], route["scheme"]):
                continue
            if method not in route["methods"] or path not in route["paths"]:
                continue
            if route["kind"] == "inference":
                try:
                    body = json.loads(content, object_pairs_hook=unique_object)
                except (ValueError, UnicodeError):
                    raise Denied("model inference requires inspectable JSON") from None
                if not isinstance(body, dict):
                    raise Denied("model request must be a JSON object")
                # Tool availability belongs to the native harness configuration. The
                # source policy applies to observable research requests/results, not
                # tool declarations or prompt text.
            if route["kind"] == "research":
                if content:
                    value = json.loads(content, object_pairs_hook=unique_object)
                    self.check_text(html.unescape(unquote(json.dumps(value, ensure_ascii=False))))
                self.check_text(parsed.geturl())
                return "research"
            return "model"
        # Removing the public-source allowlists must not turn model/cloud-tool paths into public reads.
        if host in self.model_hosts:
            raise Denied("unapproved model endpoint")
        self.check_text(parsed.geturl())
        if parsed.scheme != "https" or port != 443 or method not in ("GET", "HEAD") or content:
            raise Denied("public references require anonymous HTTPS GET/HEAD")
        public_host(host)
        if any(re.search(r"token|auth|api[-_]?key|signature|credential|session|^sig$|^key$|^x-amz-|^x-goog-", key, re.I)
               for key, _ in parse_qsl(parsed.query)):
            raise Denied("credentials in public URL are not permitted")
        return "public"

    def response(self, data, content_type):
        if len(data) > self.max_public_bytes:
            raise Denied("public response too large")
        # Binary archives can hide paths, renamed sources and fingerprints from a text filter.
        if not (content_type.startswith("text/") or "json" in content_type or "xml" in content_type):
            raise Denied("only inspectable public text is enabled; use paper HTML")
        text = data.decode("utf-8", errors="replace")
        self.check_text(html.unescape(text))
        if "json" in content_type:
            value = json.loads(text)
            self.check_text(json.dumps(value, ensure_ascii=False))
            def decoded_contents(node):
                if isinstance(node, dict):
                    # GitHub's contents API encodes source files, including Markdown, as base64.
                    if node.get("encoding") == "base64" and isinstance(node.get("content"), str):
                        self.check_text(base64.b64decode(node["content"]).decode("utf-8", errors="replace"))
                    for child in node.values():
                        decoded_contents(child)
                elif isinstance(node, list):
                    for child in node:
                        decoded_contents(child)
            decoded_contents(value)
