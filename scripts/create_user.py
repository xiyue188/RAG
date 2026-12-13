"""Provision an ordinary account offline. Run as python -m scripts.create_user USERNAME."""
import argparse
import asyncio
import sys
import warnings
from getpass import GetPassWarning, getpass

import config
from backend.db import session as db
from backend.services import identity


async def provision(username: str) -> int:
    try:
        identity.browser_origin(config.AUTH_ORIGIN, allow_local_http=config.AUTH_ALLOW_LOCAL_HTTP)
    except ValueError:
        print('请先配置有效的 AUTH_ORIGIN。', file=sys.stderr)
        return 2
    if not await db.readiness():
        print('数据库未就绪，请核对连接及迁移版本。', file=sys.stderr)
        return 2
    with warnings.catch_warnings():
        warnings.simplefilter('error', GetPassWarning)
        password = getpass('密码（15 至 128 个字符） ')
        if password != getpass('再次输入密码 '):
            print('输入不一致，未创建账号。', file=sys.stderr)
            return 2
    try:
        user = await identity.create_user(username, password)
    except ValueError:
        print('请检查账号是否重复，以及账号和密码的格式。', file=sys.stderr)
        return 2
    print(f'已创建普通账号 {user.username}')
    return 0


async def main() -> int:
    parser = argparse.ArgumentParser(description='在已迁移的隔离数据库中预建普通账号')
    parser.add_argument('username', help='3 至 64 个英文字母、数字、点、横线或下划线')
    args = parser.parse_args()
    if not sys.stdin.isatty():
        parser.error('请在交互式终端中输入密码。')
    try:
        return await provision(args.username)
    except (EOFError, GetPassWarning, KeyboardInterrupt):
        print('安全输入已中断。', file=sys.stderr)
        return 2
    except Exception:
        print('未能确认开户结果，请先核对数据库状态。', file=sys.stderr)
        return 1
    finally:
        await db.dispose_engine()


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))
