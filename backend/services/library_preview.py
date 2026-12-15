"""Read a bounded, plain-text excerpt of the exact published original."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re

from sqlalchemy import select

import config
from backend.db.models import Document, DocumentVersion
from backend.services import libraries
from rag.ingestion import extract_document, pdf_pages


@dataclass(frozen=True)
class Source:
    filename: str
    document_id: str
    version_id: str
    digest: str


async def current(sql, grant, document_id, version_id):
    row = (await sql.execute(select(Document.filename, DocumentVersion).join(DocumentVersion).where(
        Document.kb_id == grant.kb_id, Document.id == document_id, DocumentVersion.id == version_id,
        DocumentVersion.active.is_(True)))).one_or_none()
    if not row:
        raise libraries.Unavailable
    name, version = row
    if version.collection_name != config.PUBLISHED_COLLECTION:
        raise RuntimeError('Published collection changed')
    return Source(name, version.document_id, version.id, version.source_sha256)


def read(source):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,36}', source.version_id):
        raise ValueError('Invalid original identifier')
    path = config.ORIGINALS_DIR / source.version_id
    with path.open('rb') as original:
        data = original.read(10 * 1024 * 1024 + 1)
    if len(data) > 10 * 1024 * 1024 or sha256(data).hexdigest() != source.digest:
        raise ValueError('Original checksum mismatch')
    suffix = Path(source.filename).suffix.lower()
    if suffix == '.pdf':
        blocks = pdf_pages(data)
        unit = '页'
    else:
        text = extract_document(data, suffix)
        blocks = (m.group().strip() for m in re.finditer(r'[^\n]+(?:\n(?!\n)[^\n]+)*', text))
        unit = '段'
    remaining, sections, truncated = 12000, [], False
    for number, block in enumerate(blocks, 1):
        if not block:
            continue
        if len(sections) >= 100 or remaining == 0:
            truncated = True
            break
        sections.append({'location': f'第 {number} {unit}', 'text': block[:remaining]})
        if len(block) > remaining:
            truncated = True
            break
        remaining -= len(block)
    if not sections:
        raise ValueError('Empty original')
    return dict(filename=source.filename, document_id=source.document_id, version_id=source.version_id,
                sections=sections, truncated=truncated)
