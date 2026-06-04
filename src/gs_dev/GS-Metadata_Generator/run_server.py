#!/usr/bin/env python3

import http.server
import socketserver
import argparse
import urllib.parse
import os

parser = argparse.ArgumentParser(description="3DGS Viewer Server")
parser.add_argument("--ply", type=str, default="aligned_splats_step030000.splat", help="Path to the .splat file")
parser.add_argument("--json", type=str, default="labels.json", help="Path to the labels JSON file")
parser.add_argument("--port", type=int, default=8000, help="Port to run the server on")
args = parser.parse_args()

PORT = args.port

class CORSRequestHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    # 拦截路径请求，支持绝对路径
    def translate_path(self, path):
        # 解析 URL 里的路径并解码（把 %2F 转换回 /）
        parsed_path = urllib.parse.urlparse(path)
        unquoted_path = urllib.parse.unquote(parsed_path.path)
        
        # 如果请求的是系统中的绝对路径，且文件确实存在，直接放行
        if os.path.isabs(unquoted_path) and os.path.exists(unquoted_path):
            return unquoted_path
            
        # 否则回退到默认的相对路径行为（用于加载同目录下的 view_scene.html）
        return super().translate_path(path)

if __name__ == '__main__':
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("", PORT), CORSRequestHandler) as httpd:
        query_params = {'ply': args.ply, 'json': args.json}
        query_string = urllib.parse.urlencode(query_params)
        
        print(f"🚀 请在浏览器访问: http://localhost:{PORT}/view_scene.html?{query_string}")
        httpd.serve_forever()