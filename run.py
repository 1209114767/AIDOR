"""Entry point for the local annotation workbench."""
import os

import uvicorn


def create_server():
    config = uvicorn.Config(
        'app.main:app',
        host='127.0.0.1',
        port=int(os.environ.get('AIDOR_PORT', '8080')),
        proxy_headers=False,
    )
    return uvicorn.Server(config)


if __name__ == '__main__':
    create_server().run()
