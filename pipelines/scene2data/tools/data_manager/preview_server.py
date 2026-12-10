#!/usr/bin/env python3
"""Static server for the dataset preview with CORS preflight support."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class PreviewRequestHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        path = self.path.split("?", 1)[0]
        if path.endswith((".html", ".json")):
            self.send_header("Cache-Control", "no-store")
        else:
            self.send_header("Cache-Control", "public, max-age=3600")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()


def create_server(directory, port=0, bind="127.0.0.1"):
    handler = partial(PreviewRequestHandler, directory=str(directory))
    return ThreadingHTTPServer((bind, port), handler)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Serve the dataset preview with CORS preflight support.")
    parser.add_argument("--directory", type=Path, default=Path.cwd())
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--bind", default="127.0.0.1")
    args = parser.parse_args(argv)

    server = create_server(args.directory, args.port, args.bind)
    host, port = server.server_address[:2]
    print("[PreviewServer] http://%s:%s/ (root: %s)" % (
        host, port, args.directory), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
