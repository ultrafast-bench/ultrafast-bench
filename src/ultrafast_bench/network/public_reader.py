"""Anonymous public HTTPS reads, pinned to a validated public IP.

The site delegates DNS to an HTTP proxy. Resolve through a fixed DoH service,
then CONNECT to that exact IP, preserving the original TLS hostname. The public
target is not resolved a second time by the site's proxy.
Model inference continues to use mitmproxy's native streaming transport.
"""
from __future__ import annotations

import base64
from functools import lru_cache
import http.client
import ipaddress
import json
import urllib.request
from urllib.parse import unquote, urlencode, urlsplit

from ultrafast_bench.network.policy import Denied, public_address, public_host


class PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, hostname, address, upstream):
        self.tls_hostname = hostname
        if upstream:
            proxy = urlsplit(upstream)
            if proxy.scheme != "http" or not proxy.hostname:
                raise Denied("public reader requires an HTTP upstream proxy or a direct connection")
            super().__init__(proxy.hostname, proxy.port or 80, timeout=30)
            headers = {}
            if proxy.username is not None:
                credentials = unquote(proxy.username) + ":" + unquote(proxy.password or "")
                headers["Proxy-Authorization"] = "Basic " + base64.b64encode(credentials.encode()).decode()
            self.set_tunnel(address, 443, headers)
        else:
            super().__init__(address, 443, timeout=30)

    def connect(self):
        # HTTPConnection connects to the IP directly or tunnels to it through the trusted site proxy.
        http.client.HTTPConnection.connect(self)
        self.sock = self._context.wrap_socket(self.sock, server_hostname=self.tls_hostname)


class PublicReader:
    def __init__(self, max_bytes, upstream=None):
        self.max_bytes = max_bytes
        self.upstream = upstream
        proxies = {"https": upstream} if upstream else {}
        self.dns = urllib.request.build_opener(urllib.request.ProxyHandler(proxies))

    @lru_cache(maxsize=256)
    def resolve(self, host):
        host = public_host(host)
        try:
            ipaddress.ip_address(host)
        except ValueError:
            pass
        else:
            return public_address(host)
        # Prefer IPv4, then support IPv6-only sites. Cache the chosen public IP for this run.
        for record_type in (1, 28):
            query = urlencode({"name": host, "type": record_type, "edns_client_subnet": "0.0.0.0/0"})
            request = urllib.request.Request("https://dns.google/resolve?" + query,
                                             headers={"Accept": "application/dns-json"})
            with self.dns.open(request, timeout=15) as response:
                document = response.read(65537)
            if len(document) > 65536:
                raise Denied("DNS response too large")
            answer = json.loads(document)
            if answer.get("Status") != 0:
                raise Denied("public DNS resolution failed")
            addresses = [public_address(record["data"]) for record in answer.get("Answer", [])
                         if record.get("type") in (1, 28)]
            if addresses:
                return addresses[0]
        raise Denied("no public address found")

    def fetch(self, method, url):
        parsed = urlsplit(url)
        host = public_host(parsed.hostname)
        address = self.resolve(host)
        connection = PinnedHTTPSConnection(host, address, self.upstream)
        try:
            path = parsed.path or "/"
            if parsed.query:
                path += "?" + parsed.query
            authority = "[" + host + "]" if ":" in host else host
            connection.request(method, path, headers={"Host": authority,
                               "User-Agent": "UltraSpeedPublicReference/1.0", "Accept": "*/*",
                               "Accept-Encoding": "identity"})
            response = connection.getresponse()
            body = response.read(self.max_bytes + 1)
            if len(body) > self.max_bytes:
                raise Denied("public response too large")
            # The reader never follows redirects. The proxy checks Location and the subsequent request.
            headers = [(key, value) for key, value in response.getheaders()
                       if key.lower() not in {"connection", "transfer-encoding", "set-cookie", "content-length"}]
            return response.status, headers, body
        finally:
            connection.close()
