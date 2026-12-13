"""Loopback fixture for frontend-vue/tests/identity-browser.cjs. Always use fresh synthetic data."""
import asyncio
import os
from pathlib import Path
import socket
import sys
import threading
import time
from unittest.mock import patch

from alembic import command
from alembic.config import Config
from starlette.staticfiles import StaticFiles
import uvicorn


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    folder = Path(sys.argv[1]).resolve()
    if folder.parent != root / '.tmp' or not folder.name.startswith('identity-e2e-'):
        raise ValueError('Expected a temporary test folder')
    assets = StaticFiles(directory=Path(sys.argv[3]).resolve(), html=True)
    os.chdir(folder)
    sock = socket.socket()
    sock.bind(('127.0.0.1', int(sys.argv[2])))
    origin = f'http://127.0.0.1:{sock.getsockname()[1]}'
    os.environ.update(HOME=str(folder), USERPROFILE=str(folder), TEMP=str(folder), TMP=str(folder),
                      LLM_PROVIDER='openai', OPENAI_API_KEY='offline-stub', LOG_DIR='', REDIS_ENABLED='false',
                      AUTH_ORIGIN=origin, AUTH_ALLOW_LOCAL_HTTP='true', HF_HUB_OFFLINE='1',
                      DATABASE_URL=f'sqlite+aiosqlite:///{folder.as_posix()}/identity.db')
    with patch('dotenv.load_dotenv', return_value=False):
        import config
    config.CHROMA_DB_PATH = None
    config.ORIGINALS_DIR = folder / 'originals'
    cfg = Config()
    cfg.set_main_option('script_location', str(root / 'alembic'))
    command.upgrade(cfg, 'head')
    from backend.services import identity, chat_service
    from backend.db import session as db

    async def provision():
        if not await identity.has_accounts():
            for name in ('alice', 'bob'):
                await identity.create_user(name, 'only synthetic password')
        await db.dispose_engine()

    asyncio.run(provision())

    class FixedModel:
        def answer_smart_stream(self, question, results, *, conversation_context):
            assert not results
            yield 'fixed response '
            yield question

    chat_service.LLMClient = FixedModel
    from backend.main import app

    async def combined(scope, receive, send):
        static = scope['type'] == 'http' and (scope['path'] == '/' or scope['path'].startswith('/assets/'))
        await (assets if static else app)(scope, receive, send)

    server = uvicorn.Server(uvicorn.Config(combined, lifespan='on', log_level='warning', access_log=False))

    def stop_on_eof():
        while not server.started and not server.should_exit:
            time.sleep(.05)
        print('LOCAL_READY ' + origin, flush=True)
        sys.stdin.readline()
        server.should_exit = True

    threading.Thread(target=stop_on_eof, daemon=True).start()
    server.run(sockets=[sock])


if __name__ == '__main__':
    main()
