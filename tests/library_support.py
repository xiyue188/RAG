"""Synthetic accounts and immutable document versions in the isolated test database."""
from contextlib import asynccontextmanager
from uuid import uuid4

import config
from backend.db.models import Document, DocumentVersion
from test_identity_access import BASE, application, client, sign_in

LIBS = BASE + '/libraries'


async def create(http, name='海岸手记'):
    response = await http.post(LIBS, json={'name': name})
    assert response.status_code == 201, response.text
    return response.json()['kb_id']


async def grant(http, kb_id, role='viewer', **extra):
    response = await http.put(f'{LIBS}/{kb_id}/members', json={'username': 'bob', 'role': role, **extra})
    assert response.status_code == 200, response.text
    return response.json()['member_id']


async def document(db, kb_id, filename='手记.pdf', *, active=True):
    doc, version = str(uuid4()), str(uuid4())
    async with db.session_scope() as sql:
        sql.add(Document(id=doc, kb_id=kb_id, filename=filename))
        await sql.flush()
        sql.add(DocumentVersion(id=version, document_id=doc, active=active, chunk_count=1,
                                collection_name=config.PUBLISHED_COLLECTION, source_sha256='0' * 64))
    return doc, version


@asynccontextmanager
async def accounts():
    app = application()
    async with client(app) as alice, client(app) as bob:
        await sign_in(alice, 'alice')
        await sign_in(bob, 'bob')
        yield alice, bob
