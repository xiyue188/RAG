"""Library ownership, membership and published resources. Never infer membership from a system role."""
from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass

from sqlalchemy import or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import DBAPIError

import config
from backend.db.models import Document, DocumentVersion, IngestTask, Library, LibraryMember, Session, User, utcnow
from backend.db.session import session_scope
from backend.services import identity


class NotSignedIn(Exception):
    pass


class Unavailable(Exception):
    """Unknown and inaccessible resources have the same external result."""


class Forbidden(Exception):
    pass


class Conflict(Exception):
    pass


@dataclass(frozen=True)
class Grant:
    kb_id: str
    member_id: str | None
    role: str


@asynccontextmanager
async def operation(token, actor_id):
    async with session_scope() as sql:
        principal = await identity.locked_user(sql, token)
        if not principal or principal.id != actor_id:
            raise NotSignedIn
        yield sql


async def authorize(sql, actor_id, kb_id, *, manage=False, exclusive=False) -> Grant:
    # Membership changes take the same library lock exclusively. Do not retain it during generation.
    library = await sql.get(Library, kb_id, with_for_update={'read': not (manage or exclusive)})
    if library is None or kb_id == 'local':
        raise Unavailable
    if library.owner_id == actor_id:
        return Grant(kb_id, None, 'owner')
    member = await sql.scalar(select(LibraryMember).where(
        LibraryMember.kb_id == kb_id, LibraryMember.user_id == actor_id))
    if member is None:
        raise Unavailable
    if manage:
        raise Forbidden
    return Grant(kb_id, member.id, member.role)


async def list_libraries(sql, actor_id):
    grants = (await sql.scalars(select(LibraryMember).where(
        LibraryMember.user_id == actor_id).with_for_update(read=True))).all()
    by_library = {grant.kb_id: grant for grant in grants}
    query = (select(Library).where(Library.id != 'local',
             or_(Library.owner_id == actor_id, Library.id.in_(by_library))).order_by(Library.created_at, Library.id))
    entries = []
    for lib in await sql.scalars(query):
        entry = {'kb_id': lib.id, 'name': lib.name, 'role': 'owner'}
        if lib.owner_id != actor_id:
            # The same account may have left and rejoined between two page visits.
            grant = by_library[lib.id]
            entry.update(role=grant.role, member_id=grant.id)
        entries.append(entry)
    return entries, frozenset(grant.id for grant in grants)


async def create(sql, actor_id, name):
    library = Library(name=name, owner_id=actor_id)
    sql.add(library)
    await sql.flush()
    return {'kb_id': library.id, 'name': library.name, 'role': 'owner'}


async def members(sql, actor_id, kb_id):
    await authorize(sql, actor_id, kb_id, manage=True)
    owner = await sql.get(User, actor_id)
    rows = await sql.execute(select(LibraryMember, User.username).join(User)
                             .where(LibraryMember.kb_id == kb_id).order_by(User.username))
    return [{'member_id': None, 'username': owner.username, 'role': 'owner'},
            *[{'member_id': m.id, 'username': name, 'role': m.role} for m, name in rows]]


async def _end_pending_writes(sql, member):
    # A later promotion must never revive an upload that lost its write grant.
    await sql.execute(update(IngestTask).where(
        IngestTask.kb_id == member.kb_id, IngestTask.member_id == member.id,
        IngestTask.status.in_(('pending', 'running'))
    ).values(status='error', error='写入权限已变更', finished_at=utcnow()))


async def _confirmed_account(sql, username, account_id):
    # Writers may already hold the target user while waiting for this library.
    # Never wait in reverse order. SQLite already serializes with BEGIN IMMEDIATE.
    if len(account_id) != 36 or '\x00' in account_id or not username.isascii():
        raise Unavailable
    name = username.lower()
    query = select(User.id, User.username).where(
        User.id == account_id, User.username == name, User.active.is_(True))
    try:
        row = (await sql.execute(query.with_for_update(read=True, nowait=True))).one_or_none()
    except DBAPIError as exc:
        if getattr(exc.orig, 'sqlstate', None) == '55P03':  # PostgreSQL lock_not_available
            raise Conflict from None
        raise
    if row is None or row.id != account_id or row.username != name:
        raise Unavailable
    return row


async def set_member(sql, actor_id, kb_id, username, role, *, check_add=None, **target):
    await authorize(sql, actor_id, kb_id, manage=True)
    if target.keys() not in ({'account_id'}, {'member_id'}):
        raise Unavailable
    identifier, = target.values()
    if not isinstance(identifier, str) or not identifier.strip() or not isinstance(username, str):
        raise Unavailable
    identifier = identifier.strip()
    if role not in ('editor', 'viewer'):
        raise Conflict
    if 'account_id' in target:
        # A removal can overtake this request until authorize takes the library write lock.
        if check_add is not None:
            check_add()
        account = await _confirmed_account(sql, username.strip(), identifier)
        if account.id == actor_id:
            raise Conflict
        insert = sqlite_insert if sql.get_bind().dialect.name == 'sqlite' else pg_insert
        stmt = (insert(LibraryMember).values(kb_id=kb_id, user_id=account.id, role=role)
                .on_conflict_do_nothing(index_elements=[LibraryMember.kb_id, LibraryMember.user_id])
                .returning(LibraryMember.id))
        member_id = await sql.scalar(stmt)
        if member_id is None:
            raise Conflict
    else:
        member = await sql.scalar(select(LibraryMember).where(
            LibraryMember.kb_id == kb_id, LibraryMember.id == identifier).with_for_update())
        if member is None:
            raise Conflict
        account = await _confirmed_account(sql, username.strip(), member.user_id)
        if member.role == 'editor' and role == 'viewer':
            await _end_pending_writes(sql, member)
        member.role = role
        await sql.flush()
        member_id = member.id
    return {'member_id': member_id, 'username': account.username, 'role': role}


async def remove_member(sql, actor_id, kb_id, member_id):
    await authorize(sql, actor_id, kb_id, manage=True)
    member = await sql.get(LibraryMember, member_id, with_for_update=True)
    if member is None or member.kb_id != kb_id:
        raise Unavailable
    await _end_pending_writes(sql, member)
    await sql.delete(member)


async def published(sql, grant: Grant):
    query = (select(Document.filename, DocumentVersion).join(DocumentVersion)
             .where(Document.kb_id == grant.kb_id, DocumentVersion.active.is_(True))
             .order_by(Document.filename))
    rows = (await sql.execute(query)).all()
    if any(v.collection_name != config.PUBLISHED_COLLECTION for _, v in rows):
        raise RuntimeError('Published collection changed')
    return [{'filename': name, 'document_id': v.document_id, 'version_id': v.id, 'chunk_count': v.chunk_count}
            for name, v in rows]


@dataclass(frozen=True)
class LibraryScope:
    kb_id: str
    member_id: str | None
    all_documents: bool
    documents: tuple[tuple[str, str, int], ...]

    @property
    def versions(self):
        return {version: count for _, version, count in self.documents}

    def snapshot(self):
        return {'kb_id': self.kb_id, 'member_id': self.member_id, 'all_documents': self.all_documents,
                'versions': {doc: version for doc, version, _ in self.documents}}

    async def recheck(self, sql, actor_id):
        grant = await authorize(sql, actor_id, self.kb_id)
        if grant.member_id != self.member_id:
            raise Unavailable
        # New releases outside this selection never expand an in-flight request.
        if self.documents:
            current = await _versions(sql, grant, [doc for doc, _, _ in self.documents])
            if current.documents != self.documents:
                raise Unavailable


async def _versions(sql, grant, ids):
    query = (select(Document.id, DocumentVersion.id, DocumentVersion.chunk_count, DocumentVersion.collection_name)
             .join(DocumentVersion).where(Document.kb_id == grant.kb_id, DocumentVersion.active.is_(True))
             .order_by(Document.id))
    if ids is not None:
        query = query.where(Document.id.in_(ids))
    rows = (await sql.execute(query)).all() if ids != [] else []
    if ids is not None and len(rows) != len(ids):
        raise Unavailable
    if any(collection != config.PUBLISHED_COLLECTION for *_, collection in rows):
        raise RuntimeError('Published collection changed')
    return LibraryScope(grant.kb_id, grant.member_id, ids is None,
                        tuple((doc, version, size) for doc, version, size, _ in rows))


async def select_scope(sql, actor_id, kb_id, document_ids):
    grant = await authorize(sql, actor_id, kb_id)
    return await _versions(sql, grant, document_ids)


async def restore_scope(sql, actor_id, saved) -> LibraryScope:
    """历史和运行始终核对原有授权及版本，全库请求也不能引入后来新增的文档。"""
    grant = await authorize(sql, actor_id, saved['kb_id'])
    if grant.member_id != saved['member_id']:
        raise Unavailable
    current = await _versions(sql, grant, list(saved['versions']))
    if current.snapshot()['versions'] != saved['versions']:
        raise Unavailable
    return LibraryScope(grant.kb_id, grant.member_id, saved['all_documents'], current.documents)


async def check_history(sql, actor_id, session_id):
    meta = await sql.scalar(select(Session.meta).where(Session.id == session_id, Session.owner_id == actor_id))
    if meta is None or 'library_scope' not in meta:
        return meta, None
    return meta, await restore_scope(sql, actor_id, meta['library_scope'])


async def bind_chat(actor_id, session_id, *, retrieval, kb_id, document_ids):
    """Resolve only owned chats. History keeps the saved selection even when the library grows."""
    async with session_scope() as sql:
        saved = None
        if session_id is not None:
            meta, original = await check_history(sql, actor_id, session_id)
            if meta is None:
                raise Unavailable
            if retrieval is None:
                return original
            saved = meta.get('library_scope')
        if retrieval is None:
            return None
        scope = None
        if retrieval:
            scope = await select_scope(sql, actor_id, kb_id, document_ids)
        if session_id is not None and saved != (scope.snapshot() if scope else None):
            raise Conflict
        return scope
