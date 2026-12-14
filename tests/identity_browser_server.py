"""Loopback fixture: identity_browser_server.py FOLDER PORT BUILD [--library] [--keep-alive]."""
import argparse
import asyncio
from contextlib import ExitStack
import os
from pathlib import Path
import socket
import sys
import threading
import time
from unittest.mock import patch


def arguments(root):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('folder', type=Path, help='existing .tmp/identity-e2e-* directory')
    parser.add_argument('port', type=int, help='loopback port, 0 for automatic allocation')
    parser.add_argument('build', type=Path, help='frontend build directory')
    parser.add_argument('--library', action='count', default=0, help='seed the synthetic ocean library')
    parser.add_argument('--keep-alive', action='count', default=0, help='ignore stdin EOF for background use')
    args = parser.parse_args()
    if args.library > 1 or args.keep_alive > 1:
        parser.error('each flag may only be specified once')
    if not 0 <= args.port <= 65535:
        parser.error('port must be between 0 and 65535')
    args.folder = args.folder.resolve()
    args.build = args.build.resolve()
    if (args.folder.parent != root / '.tmp' or not args.folder.name.startswith('identity-e2e-')
            or not args.folder.is_dir()):
        parser.error('expected an existing .tmp/identity-e2e-* directory')
    if not args.build.is_dir():
        parser.error('expected a frontend build directory')
    return args


def loopback_only(event, args):
    # Covers connect_ex as well as connect. Windows asyncio needs a loopback socket pair.
    if event in ('socket.connect', 'socket.sendto', 'socket.sendmsg'):
        address = args[1]
        if not isinstance(address, tuple):
            return
        host = address[0]
    elif event in ('socket.getaddrinfo', 'socket.gethostbyname', 'socket.gethostbyaddr'):
        host = args[0]
    else:
        return
    if host not in ('127.0.0.1', '::1'):
        raise PermissionError('External networking is disabled in the browser fixture')


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    args = arguments(root)
    sys.addaudithook(loopback_only)
    with socket.socket() as sock, ExitStack() as resources:
        sock.bind(('127.0.0.1', args.port))
        serve(root, args, sock, resources)


def serve(root, args, sock, resources):
    folder = args.folder
    os.chdir(folder)
    origin = f'http://127.0.0.1:{sock.getsockname()[1]}'
    os.environ.update(HOME=str(folder), USERPROFILE=str(folder), TEMP=str(folder), TMP=str(folder),
                      LLM_PROVIDER='openai', OPENAI_API_KEY='offline-stub', LOG_DIR='', REDIS_ENABLED='false',
                      AUTH_ORIGIN=origin, AUTH_ALLOW_LOCAL_HTTP='true', HF_HUB_OFFLINE='1',
                      ANONYMIZED_TELEMETRY='false', TRANSFORMERS_OFFLINE='1',
                      DATABASE_URL=f'sqlite+aiosqlite:///{folder.as_posix()}/identity.db')
    if args.library:
        os.environ.update(COLLECTION_NAME='identity', EMBEDDING_MODEL_NAME='tiny_2d',
                          RATE_LIMIT_PER_MINUTE='600')

    from alembic import command
    from alembic.config import Config
    from starlette.staticfiles import StaticFiles
    import uvicorn

    assets = StaticFiles(directory=args.build, html=True)
    with patch('dotenv.load_dotenv', return_value=False):
        import config
    config.CHROMA_DB_PATH = None
    config.DATA_DIR = folder / 'documents'
    config.DB_DIR = folder / 'chroma'
    config.ORIGINALS_DIR = folder / 'originals'
    cfg = Config()
    cfg.set_main_option('script_location', str(root / 'alembic'))
    command.upgrade(cfg, 'head')
    from backend.services import identity, chat_service
    from backend.db import session as db

    class FixedModel:
        def answer_smart_stream(self, question, results, *, conversation_context):
            if args.library:
                if results:
                    yield '【本地联测 · 合成资料】' + results[0]['document']
                    return
                yield '【本地联测 · 通用回答】\n\n'
            yield 'fixed response '
            yield question

        def answer_with_citations_stream(self, question, results, conversation_context):
            yield '【本地联测 · 合成资料】'
            for index, row in enumerate(results, 1):
                yield f"{row['document']}[doc_{index}]"

    chat_service.LLMClient = FixedModel
    if args.library:
        from identity_browser_library import ocean_retriever, seed_library
        service = chat_service.get_chat_service()
        service.retriever = resources.enter_context(ocean_retriever(config.DB_DIR))

    async def provision():
        try:
            if not await identity.has_accounts():
                for name in ('alice', 'bob'):
                    await identity.create_user(name, 'only synthetic password')
            if args.library:
                await seed_library(service.retriever)
        finally:
            await db.dispose_engine()

    asyncio.run(provision())
    from backend.main import app

    async def combined(scope, receive, send):
        static = scope['type'] == 'http' and (scope['path'] == '/' or scope['path'].startswith('/assets/'))
        await (assets if static else app)(scope, receive, send)

    server = uvicorn.Server(uvicorn.Config(combined, lifespan='on', log_level='warning', access_log=False))

    def notify_ready():
        while not server.started and not server.should_exit:
            time.sleep(.05)
        if not server.started or not app.state.ready:
            server.should_exit = True
            return
        print('LOCAL_READY ' + origin, flush=True)
        if not args.keep_alive:
            sys.stdin.readline()
            server.should_exit = True

    threading.Thread(target=notify_ready, daemon=True).start()
    server.run(sockets=[sock])


if __name__ == '__main__':
    main()
