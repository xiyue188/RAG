import { API_BASE_URL } from '../constants/index.ts';
import { markOccurrences } from '../utils/occurrences.ts';
import type { CitationDetail, Evidence, Message } from '../types';

export type SessionLink = {session_id: string; title: string | null};
type Page = {sessions: SessionLink[]; next_cursor: string | null};
type SavedTurn = {question: string; content: string; traceId: string};
type StoredCitation = Omit<CitationDetail, 'chunkId' | 'content'> & {chunk_id: string; number: number};
type Replay = {
  session_id: string; trace_id: string; status: string; query: string; answer: string;
  replay_source: string; replay_status: 'complete' | 'corrupt' | 'not_recorded';
  context_evidence: (Evidence & {citations?: StoredCitation[]}) | null;
};

export class ReplayError extends Error {
  readonly status: number;
  constructor(status = 0) {
    super('会话记录不可用');
    this.status = status;
  }
}

function check(ok: unknown): asserts ok {
  if (!ok) throw new ReplayError();
}

async function read(ownerId: string, path: string, signal: AbortSignal) {
  signal.throwIfAborted();
  check(ownerId.trim());
  const response = await fetch(`${API_BASE_URL}/${path}`, {
    method:'GET', mode:'same-origin', credentials:'same-origin', redirect:'error', cache:'no-store',
    headers:{'X-Workspace-User':ownerId}, signal,
  });
  if (response.status !== 200) throw new ReplayError(response.status);
  const data: unknown = await response.json();
  signal.throwIfAborted();
  return data;
}

export async function listSessions(ownerId: string, signal: AbortSignal, cursor?: string): Promise<Page> {
  const query = cursor ? `?cursor=${encodeURIComponent(cursor)}` : '';
  const page = await read(ownerId, `chat/sessions${query}`, signal) as Page;
  check(Array.isArray(page?.sessions) && page.sessions.length <= 50 && page.sessions.every(row =>
    typeof row?.session_id === 'string' && /^[\w-]+$/.test(row.session_id) &&
    (row.title === null || typeof row.title === 'string')));
  const next = page.next_cursor;
  check(next === null || (typeof next === 'string' && next.length > 0 && next.length <= 512 && next !== cursor));
  return page;
}

export async function readReplay(ownerId: string, sessionId: string, turn: SavedTurn,
                                 signal: AbortSignal): Promise<Partial<Message>> {
  check(/^[\w.-]{1,36}$/.test(turn.traceId) && !/^\.{1,2}$/.test(turn.traceId));
  const data = await read(ownerId, `runs/${encodeURIComponent(turn.traceId)}/replay`, signal) as Replay;
  check(data?.replay_source === 'persisted' && data.status === 'ok' && data.session_id === sessionId &&
    data.trace_id === turn.traceId && data.query === turn.question && data.answer === turn.content);
  const replayStatus = data.replay_status;
  if (replayStatus === 'corrupt' || replayStatus === 'not_recorded') return {replayStatus};
  const evidence = data.context_evidence;
  check(replayStatus === 'complete' && evidence?.schema_version === 1 && Array.isArray(evidence.candidate) &&
    Array.isArray(evidence.context?.chunk_ids) && Array.isArray(evidence.cited?.chunk_ids) &&
    Array.isArray(evidence.citation_occurrences) && evidence.support_verification &&
    (!evidence.source || ['documents','general','disabled','insufficient'].includes(evidence.source)) &&
    (!evidence.source_policy || ['smart','strict'].includes(evidence.source_policy)));
  const candidates = new Set(evidence.candidate.map(c => c.chunk_id));
  const context = new Set(evidence.context.chunk_ids);
  const cited = new Set(evidence.cited.chunk_ids);
  const citations = evidence.citations ?? [];
  check([...context].every(id => candidates.has(id)) && [...cited].every(id => context.has(id)) &&
    Array.isArray(citations) && citations.length === cited.size);
  const numbers = new Map<number, string>();
  const citationDetails = citations.map(({number,chunk_id,file,category,relevance,locator}) => {
    check(Number.isSafeInteger(number) && number > 0 && !numbers.has(number) && cited.delete(chunk_id) &&
      typeof file === 'string' && (!locator || locator.chunk_id === chunk_id));
    numbers.set(number,chunk_id);
    return {number,chunkId:chunk_id,file,category,relevance,locator,content:''};
  });
  const marks = evidence.citation_occurrences;
  check(marks.every(m => numbers.has(m.number) && numbers.get(m.number) === m.chunk_id) &&
    new Set(marks.map(m => m.number)).size === numbers.size);
  markOccurrences(turn.content, marks, () => '');
  return {replayStatus, evidence, source:evidence.source, policy:evidence.source_policy, citationDetails};
}
