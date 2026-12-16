#!/usr/bin/env python3
"""
@file    data-server.py
         The internal data server: serves work/serve/ (model pieces, training shards, tokenized notes) to the
         workers. Native workers need nothing more than a plain file server; browser workers (the Portal's Worker
         page) also need CORS and Chrome's Private Network Access header, which this adds for the origins in
         ALLOW_ORIGINS only (space-separated; default the Portal), so other web pages opened on the network cannot
         read the data. Bind it to a private address only; nothing here should be reachable from outside.
         Usage: deploy/data-server.py 10.0.0.5 [8000]
@author  Dan Desjardins
@date    2026-12-15
"""
import functools
import os
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work', 'serve')
ALLOW = set(os.environ.get('ALLOW_ORIGINS', 'https://portal.distributed.computer').split())


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        origin = self.headers.get('Origin')
        if origin in ALLOW:
            self.send_header('Access-Control-Allow-Origin', origin)
            self.send_header('Access-Control-Allow-Private-Network', 'true')
        self.send_header('Vary', 'Origin')
        super().end_headers()

    def do_OPTIONS(self):
        if self.headers.get('Origin') not in ALLOW:
            self.send_error(403)
            return
        self.send_response(204)
        self.send_header('Access-Control-Allow-Methods', 'GET, HEAD, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', self.headers.get('Access-Control-Request-Headers') or '*')
        self.send_header('Access-Control-Max-Age', '86400')
        self.end_headers()


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit('usage: deploy/data-server.py <private address to bind> [port]')
    address, port = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8000
    print(f'serving {os.path.normpath(ROOT)} on http://{address}:{port}', file=sys.stderr)
    ThreadingHTTPServer((address, port), functools.partial(Handler, directory=ROOT)).serve_forever()
