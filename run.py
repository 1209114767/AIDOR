"""Local desktop workbench entry point. No training is started automatically."""
import os
import uvicorn

if __name__ == '__main__':
    uvicorn.run('app.main:app', host='127.0.0.1',
                port=int(os.environ.get('AIDOR_PORT', '8080')), proxy_headers=False)
