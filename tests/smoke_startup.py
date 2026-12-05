"""Start the real server with isolated synthetic state; never launch jobs."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='aidor-smoke-') as temporary:
    temp = Path(temporary)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    env = {**os.environ, 'AIDOR_CONFIG_DIR': str(temp / 'config'),
           'AIDOR_VAR_DIR': str(temp / 'var'), 'AIDOR_PORT': str(port),
           'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8'}
    log = (temp / 'server.log').open('w', encoding='utf-8')
    process = subprocess.Popen([sys.executable, 'run.py'], cwd=root, env=env,
                               stdout=log, stderr=subprocess.STDOUT)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f'http://127.0.0.1:{port}'
    def get(path, headers=None):
        try:
            with opener.open(urllib.request.Request(base + path, headers=headers or {}), timeout=3) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()
    try:
        for _ in range(80):
            if process.poll() is not None:
                raise RuntimeError('server exited: ' + (temp / 'server.log').read_text(encoding='utf-8'))
            try:
                if get('/api/health')[0] == 200:
                    break
            except (OSError, urllib.error.URLError):
                time.sleep(.25)
        else:
            raise RuntimeError('startup timed out')
        checks = 1
        for path in ['/', '/static/css/app.css', '/static/js/app.js', '/api/config', '/api/tasks']:
            code, body = get(path)
            assert code == 200 and body, (path, code)
            checks += 1
        for headers, expected in [({'Host': 'attacker.invalid'}, 400),
                                  ({'Origin': 'https://attacker.invalid'}, 403),
                                  ({'Sec-Fetch-Site': 'cross-site'}, 403)]:
            assert get('/api/config', headers)[0] == expected
            checks += 1
        cfg = json.loads((temp / 'config/app_config.json').read_text(encoding='utf-8'))
        assert cfg['train']['token'] == '' and cfg['categories'] == ['object']
        assert str(temp) in cfg['input_dir']
        checks += 1
        print(f'PASS: {checks} HTTP/config checks; no training or inference submitted')
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        log.close()
