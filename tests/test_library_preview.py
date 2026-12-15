import asyncio

import pytest

import config
from backend.services import library_preview
from test_document_extraction import FIRST, IMAGE, LAST, _write_pdf
from library_support import LIBS, accounts, create, grant
from test_library_ingest import finish, queue, submit, target

pytestmark = pytest.mark.asyncio


async def _publish_markdown(owner, queue, text):
    kb = await create(owner)
    assert (await submit(owner, kb, text.encode('utf-8'))).status_code == 202
    await finish(queue)
    base = f'{LIBS}/{kb}/documents'
    doc, = (await owner.get(base)).json()['documents']
    return f"{base}/{doc['document_id']}/versions/{doc['version_id']}/preview", doc


async def test_preview_range_preserves_extracted_markdown_characters(db, queue):
    async with accounts() as (owner, _):
        prefix = '# \U00020000\n'
        excerpt = '  甲\t\n\n\n  <正文>  \n'
        text = prefix + excerpt + '末尾'
        path, doc = await _publish_markdown(owner, queue, text.replace('\n', '\r\n'))
        start, end = len(prefix), len(prefix) + len(excerpt)
        response = await owner.get(path, params={'char_start': start, 'char_end': end})
        assert response.status_code == 200, response.text
        assert response.headers['cache-control'] == 'no-store'
        body = response.json()
        section, = body['sections']
        assert section['location'] and '正文' not in section['location']
        assert body == {
            'filename': 'notes.md', 'document_id': doc['document_id'], 'version_id': doc['version_id'],
            'char_start': start, 'char_end': end, 'truncated': False,
            'sections': [{'location': section['location'], 'text': excerpt}],
        }


async def test_preview_range_limits_length_but_allows_offsets_beyond_default_preview(db, queue):
    async with accounts() as (owner, _):
        path, _ = await _publish_markdown(owner, queue, 'x' * 12001 + '尾段')
        default = (await owner.get(path)).json()
        assert default['truncated'] is True and default['sections'][0]['text'] == 'x' * 12000
        assert 'char_start' not in default and 'char_end' not in default
        for start, end, expected in [(12001, 12003, '尾段'), (0, 12000, 'x' * 12000)]:
            response = await owner.get(path, params={'char_start': start, 'char_end': end})
            assert response.status_code == 200, response.text
            body = response.json()
            assert body['truncated'] is False
            assert (body['char_start'], body['char_end']) == (start, end)
            assert [section['text'] for section in body['sections']] == [expected]


async def test_preview_range_rejects_missing_invalid_oversize_and_out_of_bounds(db, queue):
    async with accounts() as (owner, _):
        path, _ = await _publish_markdown(owner, queue, 'x' * 12001)
        for params in [
            {'char_start': 0}, {'char_end': 1}, {'char_start': -1, 'char_end': 1},
            {'char_start': 0, 'char_end': 0}, {'char_start': 5, 'char_end': 4},
            {'char_start': '0.5', 'char_end': 2}, {'char_start': 0, 'char_end': 12001},
            {'char_start': 12000, 'char_end': 12002}, {'char_start': 12001, 'char_end': 12002},
        ]:
            response = await owner.get(path, params=params)
            assert response.status_code == 422, params
            assert 'sections' not in response.json()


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
        unavailable = await owner.get(path, params={'char_start': 0, 'char_end': 7})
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
        excerpt = await owner.get(path, params={'char_start': 3, 'char_end': 9})
        assert [row['text'] for row in excerpt.json()['sections']] == ['st\n\nla']


@pytest.mark.parametrize('params', [{}, {'char_start': 0, 'char_end': 15}])
async def test_revocation_during_preview_discards_extracted_content(db, queue, monkeypatch, params):
    async with accounts() as (owner, reader):
        kb = await create(owner)
        member = await grant(owner, kb, reader)
        base = f'{LIBS}/{kb}'
        await submit(owner, kb, b'never delivered')
        await finish(queue)
        doc, = (await owner.get(base + '/documents')).json()['documents']
        path = f"{base}/documents/{doc['document_id']}/versions/{doc['version_id']}/preview"
        read, loop = library_preview.read, asyncio.get_running_loop()
        def revoke(source, **kwargs):
            content = read(source, **kwargs)
            request = owner.delete(f'{base}/members/{member}')
            assert asyncio.run_coroutine_threadsafe(request, loop).result(5).status_code == 204
            return content
        monkeypatch.setattr(library_preview, 'read', revoke)
        response = await reader.get(path, headers={'X-Library-Member': member}, params=params)
        assert response.status_code == 404 and 'never delivered' not in response.text
