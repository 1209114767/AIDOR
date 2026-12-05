"""Exercise the ASGI server on loopback with temporary settings and data."""
import json
import logging
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import create_server


def smoke_test(temp):
    os.environ['AIDOR_CONFIG_DIR'] = str(temp / 'config')
    os.environ['AIDOR_VAR_DIR'] = str(temp / 'var')
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
        os.environ['AIDOR_PORT'] = str(port)
        server = create_server()
        thread = threading.Thread(target=server.run, kwargs={'sockets': [listener]})
        thread.start()

        def get(path, headers=None):
            request = urllib.request.Request(f'http://127.0.0.1:{port}{path}', headers=headers or {})
            try:
                with opener.open(request, timeout=5) as response:
                    return response.status, response.read()
            except urllib.error.HTTPError as error:
                return error.code, error.read()

        try:
            deadline = time.monotonic() + 25
            while not server.started:
                if not thread.is_alive() or time.monotonic() >= deadline:
                    raise RuntimeError('Server failed to start')
                time.sleep(.05)
            assert get('/openapi.json')[0] == 200
            for path in ['/', '/static/css/app.css', '/static/js/app.js', '/api/config', '/api/tasks']:
                code, body = get(path)
                assert code == 200 and body, (path, code)
            for headers, expected in [({'Host': 'attacker.invalid'}, 400),
                                      ({'Origin': 'https://attacker.invalid'}, 403),
                                      ({'Sec-Fetch-Site': 'cross-site'}, 403)]:
                assert get('/api/config', headers)[0] == expected
            cfg = json.loads((temp / 'config/app_config.json').read_text(encoding='utf-8'))
            assert cfg['train']['token'] == '' and cfg['categories'] == ['object']
            assert str(temp) in cfg['input_dir']
        finally:
            server.should_exit = True
            thread.join(timeout=15)
            if thread.is_alive():
                raise RuntimeError('ASGI server failed to shut down')
            logging.shutdown()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='aidor-smoke-') as temporary:
        smoke_test(Path(temporary))
    print('PASS: 10 HTTP/config checks; server stopped and temporary state removed')
