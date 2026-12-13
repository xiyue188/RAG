from unittest.mock import AsyncMock, Mock

import pytest

import config


@pytest.mark.asyncio
async def test_provision_requires_origin_ready_database_and_confirmed_secret(db, monkeypatch, capsys):
    import importlib.util
    assert importlib.util.find_spec('scripts.create_user'), 'No controlled account provisioning entry'
    from scripts import create_user as cli
    from backend.services import identity

    secret = 'synthetic provisioning password'
    reader = Mock(side_effect=[secret, 'other', secret, secret, secret, secret])
    monkeypatch.setattr(cli, 'getpass', reader)
    monkeypatch.setattr(config, 'AUTH_ORIGIN', None)
    assert await cli.provision('reader') != 0
    monkeypatch.setattr(config, 'AUTH_ORIGIN', 'https://brain.test')
    assert await cli.provision('reader') != 0
    reader.assert_not_called()
    monkeypatch.setattr(db, 'readiness', AsyncMock(return_value=True))
    assert await cli.provision('reader') != 0
    assert not await identity.has_accounts()
    assert await cli.provision('reader') == 0
    assert (await identity.login('reader', secret))[0].role == 'user'
    assert await cli.provision('reader') != 0
    captured = capsys.readouterr()
    assert secret not in captured.out + captured.err
