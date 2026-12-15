import asyncio

import pytest

import config
from backend.services import library_preview
from test_document_extraction import FIRST, IMAGE, LAST, _write_pdf
from library_support import LIBS, accounts, create, grant
from test_library_ingest import finish, queue, submit, target

pytestmark = pytest.mark.asyncio


async def test_preview_is_bound_to_current_version_and_grant(db, queue):
    async with accounts() as (owner, reader):
        kb = await create(owner)
        other = await create(owner, 'another')
        base = f'{LIBS}/{kb}/documents'
        assert (await submit(owner, kb, b'first\n\nlast')).status_code == 202
        await finish(queue)
        doc = (await owner.get(base)).json()['documents'][0]
        path = f"{base}/{doc['document_id']}/versions/{doc['version_id']}/preview"
        assert (await owner.get(path.replace(kb, other))).status_code == 404
        assert (await reader.get(path)).status_code == 404
        member = await grant(owner, kb, reader)
        headers = {'X-Library-Member': member}
        preview = await reader.get(path, headers=headers)
        assert preview.headers['cache-control'] == 'no-store'
        assert [row['text'] for row in preview.json()['sections']] == ['first', 'last']
        assert not preview.json()['truncated']
        await owner.delete(f'{LIBS}/{kb}/members/{member}')
        assert (await reader.get(path, headers=headers)).status_code == 404
        original = config.ORIGINALS_DIR / doc['version_id']
        original.write_bytes(b'damaged')
        unavailable = await owner.get(path)
        assert unavailable.status_code == 503 and 'damaged' not in unavailable.text
        original.unlink()
        assert (await owner.get(path)).status_code == 503
        assert (await submit(owner, kb, b'revised', **target(doc))).status_code == 202
        await finish(queue)
        assert (await owner.get(path)).status_code == 404


async def test_pdf_positions_and_scanned_replacement(db, queue, tmp_path):
    pdf = tmp_path / 'book.pdf'
    async with accounts() as (owner, _):
        kb = await create(owner)
        base = f'{LIBS}/{kb}'
        _write_pdf(pdf, FIRST, LAST)
        assert (await submit(owner, kb, pdf.read_bytes(), name=pdf.name)).status_code == 202
        await finish(queue)
        doc, = (await owner.get(base + '/documents')).json()['documents']
        path = f"{base}/documents/{doc['document_id']}/versions/{doc['version_id']}/preview"
        _write_pdf(pdf, FIRST, IMAGE)
        attempt = (await submit(owner, kb, pdf.read_bytes(), name=pdf.name, **target(doc))).json()
        await finish(queue)
        failed = (await owner.get(base + '/tasks/' + attempt['task_id'])).json()
        assert failed['status'] == 'error' and '第 2 页' in failed['error']
        assert (await owner.get(path)).json()['sections'] == [
            {'location':'第 1 页', 'text':'first'}, {'location':'第 2 页', 'text':'last'}]


async def test_revocation_during_preview_discards_extracted_content(db, queue, monkeypatch):
    async with accounts() as (owner, reader):
        kb = await create(owner)
        member = await grant(owner, kb, reader)
        base = f'{LIBS}/{kb}'
        await submit(owner, kb, b'never delivered')
        await finish(queue)
        doc, = (await owner.get(base + '/documents')).json()['documents']
        path = f"{base}/documents/{doc['document_id']}/versions/{doc['version_id']}/preview"
        read, loop = library_preview.read, asyncio.get_running_loop()
        def revoke(source):
            content = read(source)
            request = owner.delete(f'{base}/members/{member}')
            assert asyncio.run_coroutine_threadsafe(request, loop).result(5).status_code == 204
            return content
        monkeypatch.setattr(library_preview, 'read', revoke)
        response = await reader.get(path, headers={'X-Library-Member': member})
        assert response.status_code == 404 and 'never delivered' not in response.text
