"""Subnet-scoped, read-only gateway for an existing loopback review server.

No shell execution, writable API, arbitrary upstream, or filesystem serving.
Run separately from the immutable processing code and existing SSH tunnel.
"""
import argparse
import http.client
import ipaddress
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit


PAGES = {'/comparison', '/specialists', '/screening', '/manual', '/results', '/intermediates', '/architecture', '/overview', '/timing', '/lineage'}
READS = {'/api/annotation-comparison', '/comparison-video', '/comparison-frame', '/api/badcase-specialists', '/specialists-media', '/specialists-video', '/api/physical-screening', '/screening-media', '/screening-video', '/api/collections', '/api/catalog', '/api/stages', '/api/stage-result', '/api/stage-preview',
         '/api/architecture', '/api/trace', '/api/benchmark-comparison', '/media', '/stage-media'}
NOTICE = ('<div id="lan-readonly-notice" role="note" style="padding:10px 18px;background:#fff4da;color:#694b15;'
          'font:13px/1.6 sans-serif">公司 Wi-Fi · 只读演示。可查看视频、阶段结果与单帧来源；'
          '不可修改复核、发布或启动计算。独立 Marquez 页面未开放。'
          '<a href="/lineage" style="color:#136e68;margin-left:12px">本批血缘记录</a></div>')


def add_notice(html):
    """Insert as a body-level sibling, never inside an application's grid.

    The compact manual pages omit body/head tags and begin their body with main.
    Pages with an explicit body (notably architecture) can nest main in a grid.
    """
    body = re.search(r'<body\b[^>]*>', html, re.IGNORECASE)
    if body:
        return html[:body.end()] + NOTICE + html[body.end():]
    # Supported compact page template: styles directly followed by root main.
    compact = re.search(r'</style>\s*(?=<main\b)', html, re.IGNORECASE)
    if compact:
        return html[:compact.end()] + NOTICE + html[compact.end():]
    if html.lstrip().startswith('<main>'):
        return NOTICE + html
    return html  # Unknown template: do not risk breaking the DOM layout.


def handler(bind, port, network, upstream_port):
    allowed_network = ipaddress.ip_network(network)
    host = f'{bind}:{port}'

    class Handler(BaseHTTPRequestHandler):
        # Do not log URLs, source paths, tokens, or response bodies.
        def log_message(self, *_args):
            pass

        def reply(self, status, message, **headers):
            body = message.encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'text/plain; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Connection', 'close')
            for key, value in headers.items():
                self.send_header(key, value)
            self.end_headers()
            if self.command != 'HEAD':
                self.wfile.write(body)

        def forward(self):
            if ipaddress.ip_address(self.client_address[0]) not in allowed_network:
                return self.reply(403, 'Only the configured Wi-Fi subnet is allowed.')
            if self.headers.get('Host') != host:
                return self.reply(403, 'Use the explicit shared Wi-Fi address.')
            url = urlsplit(self.path)
            if url.scheme or url.netloc or url.fragment:
                return self.reply(400, 'Invalid request target.')
            if url.path == '/':
                return self.reply(302, 'Read-only view', Location='/manual' + ('?' + url.query if url.query else ''))
            if url.path not in PAGES | READS:
                return self.reply(404, 'This endpoint is not shared.')
            conn = http.client.HTTPConnection('127.0.0.1', upstream_port, timeout=90)
            response_started = False
            try:
                headers = {'Accept-Encoding': 'identity'}
                if self.headers.get('Range') and url.path in {'/media', '/stage-media', '/screening-video', '/specialists-video', '/comparison-video'}:
                    headers['Range'] = self.headers['Range']
                conn.request('GET', self.path, headers=headers)
                response = conn.getresponse()
                html = url.path in PAGES and response.status == 200
                body = None
                if html:
                    body = response.read().decode('utf-8')
                    body = add_notice(body)
                    body = body.encode('utf-8')
                self.send_response(response.status)
                response_started = True
                for key, value in response.getheaders():
                    if key.lower() in {'content-type', 'content-range', 'accept-ranges',
                                       'content-security-policy', 'x-content-type-options'}:
                        self.send_header(key, value)
                    elif key.lower() == 'content-length' and not html:
                        self.send_header(key, value)
                if body is not None:
                    self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Connection', 'close')
                self.send_header('Referrer-Policy', 'no-referrer')
                self.end_headers()
                if self.command == 'HEAD':
                    return
                if body is not None:
                    self.wfile.write(body)
                else:
                    while True:
                        chunk = response.read(262144)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except (OSError, http.client.HTTPException):
                # If headers were already sent, simply close the interrupted stream.
                if not response_started and not self.wfile.closed:
                    try:
                        self.reply(502, 'Display tunnel unavailable. Ask the host to reconnect.')
                    except OSError:
                        pass
            finally:
                conn.close()

        def do_GET(self):
            self.forward()

        def do_HEAD(self):
            self.forward()

        def readonly(self):
            self.reply(405, 'Read-only sharing: changes and model execution are disabled.', Allow='GET, HEAD')

        do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = do_CONNECT = readonly

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bind', required=True)
    parser.add_argument('--network', required=True)
    parser.add_argument('--port', type=int, default=8137)
    parser.add_argument('--upstream-port', type=int, default=8137)
    args = parser.parse_args()
    address = ipaddress.ip_address(args.bind)
    network = ipaddress.ip_network(args.network)
    if address.version != 4 or address.is_loopback or address.is_unspecified or not address.is_private or address not in network:
        parser.error('Bind must be an explicit private IPv4 address within the configured Wi-Fi subnet.')
    ThreadingHTTPServer((args.bind, args.port), handler(args.bind, args.port, args.network, args.upstream_port)).serve_forever()


if __name__ == '__main__':
    main()
