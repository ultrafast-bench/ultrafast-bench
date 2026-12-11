"""Verify the open-source reader cannot turn public names into LAN connections."""
import io
import json
import unittest
from unittest.mock import Mock, patch

from ultrafast_bench.network.policy import Denied
from ultrafast_bench.network.public_reader import PublicReader, PinnedHTTPSConnection


class PublicReaderTests(unittest.TestCase):
    def setUp(self):
        self.reader = PublicReader(1024, "http://proxy.example:3128")

    def dns_response(self, *addresses):
        return io.BytesIO(json.dumps({"Status": 0, "Answer": [{"type": 1, "data": ip} for ip in addresses]}).encode())

    def test_dns_results_must_all_be_public(self):
        for addresses in [("127.0.0.1",), ("10.1.2.3",), ("93.184.215.14", "169.254.169.254")]:
            with self.subTest(addresses=addresses), patch.object(self.reader.dns, "open", return_value=self.dns_response(*addresses)):
                with self.assertRaises(Denied):
                    self.reader.resolve("arbitrary-public-name.example")

    def test_dns_pin_prevents_a_later_rebind(self):
        with patch.object(self.reader.dns, "open", side_effect=[self.dns_response("93.184.215.14"), self.dns_response("127.0.0.1")]) as query:
            self.assertEqual(self.reader.resolve("site.example"), "93.184.215.14")
            self.assertEqual(self.reader.resolve("site.example"), "93.184.215.14")
            self.assertEqual(query.call_count, 1)

    def test_connect_uses_pinned_ip_and_tls_checks_original_hostname(self):
        connection = PinnedHTTPSConnection("site.example", "93.184.215.14", "http://proxy.example:3128")
        self.assertEqual((connection.host, connection.port), ("proxy.example", 3128))
        self.assertEqual((connection._tunnel_host, connection._tunnel_port), ("93.184.215.14", 443))
        connection._context = Mock()
        with patch("http.client.HTTPConnection.connect") as connect:
            connection.sock = Mock()
            raw_socket = connection.sock
            connection.connect()
            connect.assert_called_once_with(connection)
        connection._context.wrap_socket.assert_called_once_with(raw_socket, server_hostname="site.example")

    def test_reader_cannot_forward_client_auth_and_does_not_follow_redirects(self):
        with patch.object(self.reader, "resolve", return_value="93.184.215.14"), \
             patch("ultrafast_bench.network.public_reader.PinnedHTTPSConnection") as connection:
            server = connection.return_value
            server.getresponse.return_value = Mock(status=302, read=Mock(return_value=b"body"),
                                                    getheaders=Mock(return_value=[("Location", "https://10.0.0.1/"),
                                                                                 ("Set-Cookie", "token=secret")]))
            status, headers, body = self.reader.fetch("GET", "https://site.example/path?q=kernel")
            self.assertEqual(status, 302)
            self.assertEqual(headers, [("Location", "https://10.0.0.1/")])
            self.assertEqual(connection.call_count, 1)
            sent = server.request.call_args.kwargs["headers"]
            self.assertNotIn("Authorization", sent)
            self.assertNotIn("Cookie", sent)
            self.assertEqual(sent["Host"], "site.example")
            server.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
