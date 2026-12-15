"""Loopback fixture: identity_browser_server.py FOLDER PORT BUILD [--library] [--keep-alive | --hold-embedding]."""
import argparse
import asyncio
from contextlib import ExitStack
import os
from pathlib import Path
import re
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--keep-alive', action='count', default=0, help='ignore stdin EOF for background use')
    mode.add_argument('--hold-embedding', action='count', default=0, help='pause uploads until stdin receives release')
    args = parser.parse_args()
    if max(args.library, args.keep_alive, args.hold_embedding) > 1:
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
    os.environ.update(HOME=str(folder), USERPROFILE=str(folder), TEMP=str(folder), TMP=str(folder), TMPDIR=str(folder),
                      COLLECTION_NAME='identity', EMBEDDING_MODEL_NAME='tiny_2d',
                      LLM_PROVIDER='openai', OPENAI_API_KEY='offline-stub', LOG_DIR='', REDIS_ENABLED='false',
                      AUTH_ORIGIN=origin, AUTH_ALLOW_LOCAL_HTTP='true', HF_HUB_OFFLINE='1',
                      ANONYMIZED_TELEMETRY='false', TRANSFORMERS_OFFLINE='1',
                      DATABASE_URL=f'sqlite+aiosqlite:///{folder.as_posix()}/identity.db')
    if args.library:
        os.environ['RATE_LIMIT_PER_MINUTE'] = '600'

    from alembic import command
    from alembic.config import Config
    from starlette.staticfiles import StaticFiles
    import uvicorn

    assets = StaticFiles(directory=args.build, html=True)
    with patch('dotenv.load_dotenv', return_value=False):
        import config
    config.DATA_DIR = folder / 'documents'
    config.DB_DIR = folder / 'chroma'
    config.CHROMA_DB_PATH = str(config.DB_DIR)
    config.ORIGINALS_DIR = folder / 'originals'
    cfg = Config()
    cfg.set_main_option('script_location', str(root / 'alembic'))
    command.upgrade(cfg, 'head')
    from backend.services import identity, chat_service
    from backend.db import session as db

    class FixedModel(chat_service.LLMClient):
        # Strict mode checks the original answering methods. Keep the real citation
        # prompt, attempt check and parser, but never initialize a provider SDK.
        def __init__(self):
            self.provider = 'openai'

        def answer_smart_selected_stream(self, question, assessment, conversation_context=None, system_prompt=None):
            results = assessment.selected_documents
            if args.library:
                if results:
                    yield '【本地联测 · 合成资料】' + results[0]['document']
                    return
                yield '【本地联测 · 通用回答】\n\n'
            yield 'fixed response '
            yield question

        def _stream_openai(self, prompt, system_prompt, temperature, max_tokens):
            # Echo just the current documents, excluding prior turns and prompt examples.
            block = prompt.rpartition('\n文档：\n')[2].partition('\n\n问题：')[0]
            rows = re.split(r'(?:\A|\n\n)\[doc_(\d+)\] 来源: [^\n]*\n内容: ', block)
            if len(rows) < 3 or rows[0]:
                raise ValueError('Unexpected inline citation prompt')
            yield '【本地联测 · 合成资料】'
            if system_prompt == config.SYSTEM_PROMPT_STRICT:
                # A supplementary character and a literal [1] precede the real UTF-16 anchor.
                yield '样本\U0001d434[1]：'
            for index, text in zip(rows[1::2], rows[2::2], strict=True):
                yield f'{text}[doc_{index}]'

    chat_service.LLMClient = FixedModel
    from identity_browser_library import ocean_retriever, seed_library
    service = chat_service.get_chat_service()
    service.retriever = resources.enter_context(ocean_retriever(config.DB_DIR))

    async def provision():
        try:
            if not await identity.has_accounts():
                for name in ('alice', 'bob', 'carol'):
                    await identity.create_user(name, 'only synthetic password')
            if args.library:
                await seed_library(service.retriever)
        finally:
            await db.dispose_engine()

    asyncio.run(provision())
    # Pause only document encoding, after seeding. Queries and the event loop stay live.
    release = service.retriever.embedder.release
    if args.hold_embedding:
        release.clear()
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
            command = sys.stdin.readline()
            if args.hold_embedding:
                release.set()
                if command.strip() == 'release':
                    sys.stdin.readline()
            server.should_exit = True

    threading.Thread(target=notify_ready, daemon=True).start()
    server.run(sockets=[sock])


if __name__ == '__main__':
    main()
