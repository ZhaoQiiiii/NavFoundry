import http.client
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from html.parser import HTMLParser

from video2data.deploy.lan_readonly import add_notice, handler


class ReadOnlyGatewayTest(unittest.TestCase):
    def test_notice_does_not_become_a_grid_column(self):
        class Structure(HTMLParser):
            def __init__(self):
                super().__init__()
                self.stack = []
                self.grid_children = []
                self.notice_parent = None

            def handle_starttag(self, tag, attrs):
                attrs = dict(attrs)
                if self.stack and self.stack[-1][1].get('class') == 'layout':
                    self.grid_children.append(tag)
                if attrs.get('id') == 'lan-readonly-notice':
                    self.notice_parent = self.stack[-1][0]
                if tag not in {'meta', 'link', 'br', 'hr', 'img', 'input'}:
                    self.stack.append((tag, attrs))

            def handle_endtag(self, tag):
                for i in range(len(self.stack)-1, -1, -1):
                    if self.stack[i][0] == tag:
                        self.stack = self.stack[:i]
                        break

        source = ('<html><body><div class="layout">'
                  '<aside>side</aside><main>main</main></div></body></html>')
        parsed = Structure()
        parsed.feed(add_notice(source))
        self.assertEqual(parsed.notice_parent, 'body')
        self.assertEqual(parsed.grid_children, ['aside', 'main'])

    def test_compact_manual_notice_keeps_main_intact(self):
        source = '<html><style>main{display:block}</style><main><div>results</div></main>'
        result = add_notice(source)
        self.assertIn('</style><div id="lan-readonly-notice"', result)
        self.assertIn('<main><div>results</div></main>', result)
        self.assertEqual(result.count('id="lan-readonly-notice"'), 1)

    def test_read_range_and_mutation_isolation(self):
        calls = []

        class Upstream(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_GET(self):
                calls.append((self.path, self.headers.get('Range')))
                body = b'<main>stage data</main>' if self.path == '/manual' else b'abcd'
                self.send_response(206 if self.headers.get('Range') else 200)
                self.send_header('Content-Type', 'text/html' if self.path == '/manual' else 'video/mp4')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        upstream = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
        gateway = ThreadingHTTPServer(('127.0.0.1', 0), handler('192.168.71.182', 8137, '127.0.0.0/8', upstream.server_port))
        for server in (upstream, gateway):
            threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            def request(method, path, host='192.168.71.182:8137', **headers):
                conn = http.client.HTTPConnection('127.0.0.1', gateway.server_port)
                conn.request(method, path, headers={'Host': host, **headers})
                response = conn.getresponse()
                result = response.status, response.read()
                conn.close()
                return result

            self.assertIn('只读演示'.encode(), request('GET', '/manual')[1])
            self.assertEqual(request('GET', '/results')[0], 200)
            self.assertEqual(request('GET', '/media?path=approved.mp4', Range='bytes=0-3')[0], 206)
            self.assertEqual(calls[-1][1], 'bytes=0-3')
            self.assertEqual(request('GET', '/specialists')[0], 200)
            self.assertEqual(request('GET', '/specialists-video?sample=approved', Range='bytes=0-3')[0], 206)
            self.assertEqual(calls[-1][1], 'bytes=0-3')
            self.assertEqual(request('GET', '/screening')[0], 200)
            self.assertEqual(request('GET', '/screening-video?sample=approved', Range='bytes=0-3')[0], 206)
            self.assertEqual(calls[-1][1], 'bytes=0-3')
            self.assertEqual(request('GET', '/comparison')[0], 200)
            self.assertEqual(request('GET', '/api/annotation-comparison?sample=approved')[0], 200)
            self.assertEqual(request('GET', '/comparison-video?sample=approved', Range='bytes=0-3')[0], 206)
            self.assertEqual(calls[-1][1], 'bytes=0-3')
            before = len(calls)
            for method in ('POST', 'PUT', 'PATCH', 'DELETE', 'CONNECT'):
                self.assertEqual(request(method, '/api/review')[0], 405)
            self.assertEqual(request('GET', '/api/publish')[0], 404)
            self.assertEqual(request('GET', '/../../private')[0], 404)
            self.assertEqual(request('GET', '/manual', host='attacker.invalid')[0], 403)
            self.assertEqual(len(calls), before)
        finally:
            for server in (gateway, upstream):
                server.shutdown()
                server.server_close()
