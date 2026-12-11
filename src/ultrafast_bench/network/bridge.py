"""Container loopback proxy -> the only mounted, host-enforced Unix socket.

No privilege or network device is required. Stopping/replacing this relay cannot
change the host policy; the container has no external network interface.
"""
import argparse
import socket
import socketserver
import threading


def relay(left, right):
    def copy(source, target):
        try:
            while data := source.recv(65536):
                target.sendall(data)
        except OSError:
            pass
        finally:
            try:
                target.shutdown(socket.SHUT_WR)
            except OSError:
                pass
    other = threading.Thread(target=copy, args=(right, left), daemon=True)
    other.start()
    copy(left, right)
    other.join()


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        with socket.socket(socket.AF_UNIX) as upstream:
            try:
                upstream.connect(self.server.socket_path)
                relay(self.request, upstream)
            except OSError:
                pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", default="/run/usb-egress/proxy.sock")
    parser.add_argument("--port", type=int, default=3128)
    args = parser.parse_args()
    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True
    with Server(("127.0.0.1", args.port), Handler) as server:
        server.socket_path = args.socket
        server.serve_forever()
