"""Assemble a bounded, read-only replay of one persisted chat run.

This module deliberately consumes persisted facts only.  It never calls the
retriever, LLM, document preview service, or current relevance thresholds.
"""

from __future__ import annotations

import math
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from backend.db.models import Message, Run
from backend.db.session import session_scope
from backend.services.retrieval_facts import valid_record
from rag.evidence_location import (
    MAX_REPLAY_ANSWER_CHARS, MAX_REPLAY_CANDIDATES, MAX_REPLAY_OCCURRENCES,
    attach_sentence_spans,
)


def _utf16_marker(encoded_answer: bytes, offset: int, number: int) -> bool:
    if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
        return False
    marker = f'[{number}]'.encode('utf-16-le')
    start = offset * 2
    return encoded_answer[start:start + len(marker)] == marker


def _evidence_row(item) -> dict[str, Any]:
    return {
        'chunk_id': item.chunk_id,
        'file': item.file,
        'relevance': None if item.relevance is None else float(item.relevance),
        'rank': item.rank,
        'retrieved_by': item.retrieved_by,
        'used_in_answer': bool(item.used_in_answer),
    }


def _support_status(value: Any) -> dict[str, Any]:
    # Never let an unrecognized persisted label look like a verification result.
    status = (value if isinstance(value, str) and value in {'not_performed', 'not_recorded'}
              else 'not_recorded')
    return {'status': status, 'verified': None, 'verify_score': None}


def _validate_snapshot(snapshot: Any, answer: str, candidates: list[dict[str, Any]], *,
                       versions: dict[str, int] | None = None) -> dict[str, Any] | None:
    if (not isinstance(answer, str) or len(answer) > MAX_REPLAY_ANSWER_CHARS
            or len(candidates) > MAX_REPLAY_CANDIDATES):
        return None
    answer_utf16 = answer.encode('utf-16-le', errors='surrogatepass')
    answer_length = len(answer_utf16) // 2
    if (not isinstance(snapshot, dict)
            or isinstance(snapshot.get('schema_version'), bool)
            or snapshot.get('schema_version') != 1):
        return None
    if snapshot.get('answer_offset_unit') != 'utf16_code_unit':
        return None

    if ('source' in snapshot and (
            not isinstance(snapshot['source'], str)
            or snapshot['source'] not in {'documents', 'general', 'disabled', 'insufficient'}
    )) or ('source_policy' in snapshot and (
            not isinstance(snapshot['source_policy'], str)
            or snapshot['source_policy'] not in {'smart', 'strict'}
    )):
        return None
    if ('selection_reason' in snapshot and (
            not isinstance(snapshot['selection_reason'], str)
            or len(snapshot['selection_reason']) > 80
    )):
        return None
    if ('score_basis' in snapshot and (
            not isinstance(snapshot['score_basis'], str) or len(snapshot['score_basis']) > 40
    )):
        return None
    top_relevance = snapshot.get('top_relevance')
    if (top_relevance is not None and (
            isinstance(top_relevance, bool) or not isinstance(top_relevance, (int, float))
            or not math.isfinite(top_relevance) or not 0 <= top_relevance <= 1
    )):
        return None

    if any(
        not isinstance(item['chunk_id'], str) or not item['chunk_id']
        or len(item['chunk_id']) > 512
        or isinstance(item['rank'], bool) or not isinstance(item['rank'], int) or item['rank'] < 0
        or (item['file'] is not None and (
            not isinstance(item['file'], str) or len(item['file']) > 512
        ))
        or (item['retrieved_by'] is not None and (
            not isinstance(item['retrieved_by'], str) or len(item['retrieved_by']) > 128
        ))
        or (item['relevance'] is not None and (
            isinstance(item['relevance'], bool)
            or not isinstance(item['relevance'], (int, float))
            or not math.isfinite(item['relevance']) or not 0 <= item['relevance'] <= 1
        ))
        for item in candidates
    ):
        return None

    candidate_ids = [item['chunk_id'] for item in candidates]
    candidate_set = set(candidate_ids)
    context_ids = snapshot.get('context_chunk_ids')
    cited_ids = snapshot.get('cited_chunk_ids')
    occurrences = snapshot.get('citation_occurrences')
    if (not isinstance(context_ids, list) or not isinstance(cited_ids, list)
            or not isinstance(occurrences, list)
            or len(context_ids) > MAX_REPLAY_CANDIDATES
            or len(cited_ids) > MAX_REPLAY_CANDIDATES
            or len(occurrences) > MAX_REPLAY_OCCURRENCES
            or any(not isinstance(item, str) for item in context_ids + cited_ids)):
        return None
    context_set = set(context_ids)
    cited_set = set(cited_ids)
    if (len(candidate_set) != len(candidate_ids)
            or len(context_set) != len(context_ids)
            or len(cited_set) != len(cited_ids)
            or not context_set.issubset(candidate_set)
            or not cited_set.issubset(context_set)
            or any(item['used_in_answer'] != (item['chunk_id'] in cited_set)
                   for item in candidates)):
        return None

    normalized_occurrences = []
    seen_offsets: set[int] = set()
    number_to_chunk = {}
    chunk_to_number = {}
    for item in occurrences:
        if not isinstance(item, dict):
            return None
        number = item.get('number')
        chunk_id = item.get('chunk_id')
        offset = item.get('answer_offset')
        if (isinstance(number, bool) or not isinstance(number, int) or number < 1
                or not isinstance(chunk_id, str) or chunk_id not in cited_set
                or isinstance(offset, bool) or not isinstance(offset, int)
                or offset in seen_offsets or not _utf16_marker(answer_utf16, offset, number)):
            return None
        if ((number in number_to_chunk and number_to_chunk[number] != chunk_id)
                or (chunk_id in chunk_to_number and chunk_to_number[chunk_id] != number)):
            return None
        seen_offsets.add(offset)
        number_to_chunk[number] = chunk_id
        chunk_to_number[chunk_id] = number
        normalized = {
            'number': number, 'chunk_id': chunk_id, 'answer_offset': offset,
        }
        span_fields = ('sentence_idx', 'start_utf16', 'end_utf16')
        if any(field in item for field in span_fields):
            if not all(field in item for field in span_fields):
                return None
            sentence_idx, start, end = (item[field] for field in span_fields)
            marker_end = offset + len(f'[{number}]'.encode('utf-16-le')) // 2
            if (any(isinstance(value, bool) or not isinstance(value, int) or value < 0
                    for value in (sentence_idx, start, end))
                    or start > offset or end < marker_end or end > answer_length):
                return None
            normalized.update({field: item[field] for field in span_fields})
        normalized_occurrences.append(normalized)
    normalized_occurrences.sort(key=lambda item: item['answer_offset'])
    if cited_set != set(chunk_to_number):
        return None
    derived_occurrences = attach_sentence_spans(answer, normalized_occurrences)
    if len(derived_occurrences) != len(normalized_occurrences):
        return None
    derived_by_key = {
        (item['number'], item['chunk_id'], item['answer_offset']): item
        for item in derived_occurrences
    }
    span_fields = ('sentence_idx', 'start_utf16', 'end_utf16')
    for item in normalized_occurrences:
        if any(field in item for field in span_fields):
            derived = derived_by_key[(item['number'], item['chunk_id'], item['answer_offset'])]
            if any(item[field] != derived[field] for field in span_fields):
                return None

    extended = {}
    for key in ('source', 'source_policy', 'citations'):
        if key in snapshot:
            extended[key] = snapshot[key]
    citations = extended.get('citations')
    if citations is not None:
        if not isinstance(citations, list) or len(citations) != len(cited_set):
            return None
        primary_occurrences = {
            (item['number'], item['chunk_id'], item['answer_offset'])
            for item in normalized_occurrences
        }
        citation_occurrences = set()
        citation_chunks = set()
        citation_numbers = set()
        safe_citations = []
        for citation in citations:
            if not isinstance(citation, dict):
                return None
            required_fields = {
                'number', 'chunk_id', 'doc_id', 'file', 'category', 'relevance', 'occurrences'
            }
            allowed_fields = required_fields | {'locator'}
            if not required_fields.issubset(citation) or not set(citation).issubset(allowed_fields):
                return None
            chunk_id = citation.get('chunk_id')
            number = citation.get('number')
            occurrences_for_citation = citation.get('occurrences', [])
            if (not isinstance(chunk_id, str) or chunk_id not in cited_set
                    or isinstance(number, bool) or not isinstance(number, int) or number < 1
                    or not isinstance(occurrences_for_citation, list)
                    or len(occurrences_for_citation) > len(primary_occurrences) - len(citation_occurrences)
                    or any(not isinstance(citation.get(field), str) or not citation[field]
                           or len(citation[field]) > 512 for field in ('doc_id', 'file', 'category'))):
                return None
            relevance = citation.get('relevance')
            if (isinstance(relevance, bool) or not isinstance(relevance, (int, float))
                    or not math.isfinite(relevance) or not 0 <= relevance <= 1):
                return None
            if chunk_id in citation_chunks or number in citation_numbers:
                return None
            citation_chunks.add(chunk_id)
            citation_numbers.add(number)
            safe_occurrences = []
            for occurrence in occurrences_for_citation:
                if not isinstance(occurrence, dict):
                    return None
                occurrence_fields = {'number', 'answer_offset'}
                occurrence_allowed = occurrence_fields | {'sentence_idx', 'start_utf16', 'end_utf16'}
                if (not occurrence_fields.issubset(occurrence)
                        or not set(occurrence).issubset(occurrence_allowed)):
                    return None
                occurrence_number = occurrence.get('number')
                offset = occurrence.get('answer_offset')
                if (isinstance(occurrence_number, bool) or not isinstance(occurrence_number, int)
                        or isinstance(offset, bool) or not isinstance(offset, int) or offset < 0):
                    return None
                span_fields = ('sentence_idx', 'start_utf16', 'end_utf16')
                if any(field in occurrence for field in span_fields):
                    if not all(field in occurrence for field in span_fields):
                        return None
                    expected = derived_by_key.get((occurrence_number, chunk_id, offset))
                    if expected is None or any(
                        occurrence[field] != expected[field] for field in span_fields
                    ):
                        return None
                key = (occurrence_number, chunk_id, offset)
                if (occurrence_number != number or not _utf16_marker(answer_utf16, offset, number)
                        or key not in primary_occurrences or key in citation_occurrences):
                    return None
                citation_occurrences.add(key)
                safe_occurrence = {'number': number, 'answer_offset': offset}
                if all(field in occurrence for field in span_fields):
                    safe_occurrence.update({field: occurrence[field] for field in span_fields})
                elif any(field in occurrence for field in span_fields):
                    return None
                safe_occurrences.append(safe_occurrence)

            safe_citation = {
                'number': number,
                'chunk_id': chunk_id,
                'doc_id': citation['doc_id'],
                'file': citation['file'],
                'category': citation['category'],
                'relevance': float(relevance),
                'occurrences': safe_occurrences,
            }
            if 'locator' in citation:
                locator = citation['locator']
                locator_fields = {
                    'document_id', 'version_id', 'chunk_id', 'seq', 'char_start', 'char_end'
                }
                if (not isinstance(locator, dict) or set(locator) != locator_fields
                        or any(not isinstance(locator.get(field), str) or not locator[field]
                               or len(locator[field]) > 128
                               for field in ('document_id', 'version_id', 'chunk_id'))
                        or locator['chunk_id'] != chunk_id
                        or any(isinstance(locator[field], bool) or not isinstance(locator[field], int)
                               or locator[field] < 0
                               for field in ('seq', 'char_start', 'char_end'))
                        or locator['char_end'] < locator['char_start']):
                    return None
                safe_citation['locator'] = {field: locator[field] for field in (
                    'document_id', 'version_id', 'chunk_id', 'seq', 'char_start', 'char_end'
                )}
            safe_citations.append(safe_citation)
        if (citation_occurrences != primary_occurrences
                or citation_chunks != cited_set):
            return None
    elif cited_ids:
        return None

    result = {
        'schema_version': 1,
        'selection_reason': snapshot.get('selection_reason'),
        'score_basis': snapshot.get('score_basis'),
        'top_relevance': top_relevance,
        'candidate': candidates,
        'context': {'chunk_ids': list(context_ids)},
        'cited': {'chunk_ids': list(cited_ids)},
        'citation_occurrences': normalized_occurrences,
        'support_verification': _support_status(snapshot.get('support_verification')),
    }
    for key in ('source', 'source_policy'):
        if key in extended:
            result[key] = extended[key]
    if citations is not None:
        result['citations'] = safe_citations
    if 'retrieval' in snapshot:
        if not valid_record(snapshot, candidates, versions=versions):
            return None
        result['retrieval'] = snapshot['retrieval']
    return result


async def read_replay(trace_id: str, owner_id: str, *, versions: dict[str, int] | None) -> dict[str, Any] | None:
    """Read one run and its assistant message, scoped to its owner."""
    async with session_scope() as sql:
        run = (await sql.execute(
            select(Run).where(Run.trace_id == trace_id, Run.owner_id == owner_id)
            .options(selectinload(Run.steps), selectinload(Run.evidence))
        )).scalar_one_or_none()
        if run is None or run.session_id is None:
            return None
        message = (await sql.execute(
            select(Message).where(
                Message.session_id == run.session_id,
                Message.run_id == run.id,
                Message.role == 'assistant',
            ).order_by(Message.id.desc()).limit(1)
        )).scalar_one_or_none()
        if message is None:
            return None

        step = next((item for item in run.steps if item.node == 'context_evidence'), None)
        candidates = [_evidence_row(item) for item in run.evidence]
        payload = {
            'trace_id': run.trace_id,
            'session_id': run.session_id,
            'status': run.status,
            'query': run.query,
            'answer': message.content,
            'replay_status': 'complete' if step is not None else 'not_recorded',
            'replay_source': 'persisted',
            'context_evidence': None,
        }
        if step is not None:
            snapshot = _validate_snapshot(step.state_snapshot, message.content, candidates, versions=versions)
            if snapshot is None:
                payload['replay_status'] = 'corrupt'
            else:
                payload['context_evidence'] = snapshot
        return payload
