import { API_BASE_URL } from '../constants/index.ts';

export type MemberRole = 'viewer' | 'editor';
export type MemberTarget = { account_id: string; member_id?: never } | { member_id: string; account_id?: never };
export type Library = { kb_id: string; name: string; role: 'owner' | MemberRole; member_id?: string };
export type LibraryDocument = { document_id: string; filename: string; version_id: string; chunk_count: number };
export type LibraryMember = { member_id: string | null; username: string; role: 'owner' | MemberRole };
type PreviewRange = { char_start: number; char_end: number };
export type LibraryPreview = Pick<LibraryDocument, 'document_id' | 'version_id' | 'filename'> & Partial<PreviewRange> & {
  sections: { location: string; text: string }[]; truncated: boolean;
};
export type LibraryTask = {
  task_id: string; operation_id: string; filename: string; size_bytes: number;
  status: 'pending' | 'running' | 'done' | 'error'; created_at: string;
  stage?: 'parsing' | 'chunking' | 'embedding' | 'storing' | null;
  document_id: string | null; expected_version: string | null; version_id: string | null;
  retry_of: string | null; error: string | null; chunk_count: number | null;
};
export type Upload = { file: File; target?: LibraryDocument };

export class LibraryError extends Error {
  readonly status: number;
  readonly retryAfterMs?: number;

  constructor(status = 0, retryAfter?: string | null) {
    super('知识库请求未确认');
    this.status = status;
    // The request gate sends whole seconds. Keep the delay within the browser timer range.
    if (status === 429 && retryAfter && /^\d+$/.test(retryAfter)) {
      this.retryAfterMs = Math.min(Number(retryAfter) * 1000, 2_147_483_647);
    }
  }
}

function check(valid: unknown): asserts valid {
  if (!valid) throw new LibraryError();
}

function record(value: unknown): Record<string, unknown> {
  check(value && typeof value === 'object' && !Array.isArray(value));
  return value as Record<string, unknown>;
}

function id(value: unknown): value is string {
  return typeof value === 'string' && /^[a-zA-Z0-9_-]{1,36}$/.test(value);
}

export function validLibraryName(name: unknown): name is string {
  return typeof name === 'string' && !!name && name.trim() === name && Array.from(name).length <= 80 &&
    !/[\x00-\x1f\x7f]/.test(name);
}

export function validUsername(value: unknown): value is string {
  return typeof value === 'string' && /^[a-zA-Z0-9._-]{3,64}$/.test(value);
}

export function validMemberTarget(target: unknown): target is MemberTarget {
  if (!target || typeof target !== 'object' || Object.keys(target).length !== 1) return false;
  if ('account_id' in target) return typeof target.account_id === 'string' && !!target.account_id.trim();
  return 'member_id' in target && id(target.member_id);
}

function library(row: unknown): Library {
  const { kb_id, name, role, member_id } = record(row);
  check(id(kb_id) && kb_id !== 'local' && validLibraryName(name));
  if (role === 'owner') {
    check(member_id === undefined);
    return { kb_id, name, role };
  }
  check((role === 'editor' || role === 'viewer') && id(member_id));
  return { kb_id, name, role, member_id };
}

function documentRow(row: unknown): LibraryDocument {
  const { document_id, filename, version_id, chunk_count } = record(row);
  check(id(document_id) && id(version_id) && typeof filename === 'string' && filename.trim());
  check(typeof chunk_count === 'number' && Number.isSafeInteger(chunk_count) && chunk_count > 0);
  return { document_id, filename, version_id, chunk_count };
}

function taskRow(row: unknown): LibraryTask {
  const { task_id, operation_id, filename, status, stage, size_bytes, document_id, expected_version,
    version_id, retry_of, error, created_at, chunk_count } = record(row);
  check(id(task_id) && id(operation_id) && typeof filename === 'string' && filename.trim());
  check(status === 'pending' || status === 'running' || status === 'done' || status === 'error');
  check(typeof size_bytes === 'number' && Number.isSafeInteger(size_bytes) && size_bytes >= 0);
  check(typeof created_at === 'string' && created_at && (error === null || typeof error === 'string'));
  check((document_id === null || id(document_id)) && (retry_of === null || id(retry_of)));
  check(expected_version === null || (id(expected_version) && document_id));
  check(version_id === null || id(version_id));
  check(chunk_count === null || (typeof chunk_count === 'number' && Number.isSafeInteger(chunk_count) && chunk_count > 0));
  if (status === 'done') check(document_id && version_id && chunk_count && error === null);
  else check(version_id === null);
  const runningStage = status === 'running' && (stage === 'parsing' || stage === 'chunking' ||
    stage === 'embedding' || stage === 'storing') ? stage : null;
  return { task_id, operation_id, filename, status, stage:runningStage, size_bytes, document_id, expected_version,
    version_id, retry_of, error, created_at, chunk_count };
}

function member(row: unknown): LibraryMember {
  const { member_id, username, role } = record(row);
  check(validUsername(username) && username === username.toLowerCase());
  if (role === 'owner') {
    check(member_id === null);
    return { member_id, username, role };
  }
  check((role === 'editor' || role === 'viewer') && id(member_id));
  return { member_id, username, role };
}

function rows<T>(body: unknown, key: string, parse: (row: unknown) => T, ...unique: (keyof T)[]): T[] {
  const values = record(body)[key];
  check(Array.isArray(values));
  const result = values.map(parse);
  for (const field of unique) check(new Set(result.map(row => row[field])).size === result.length);
  return result;
}

export function libraryApi(ownerId: string) {
  async function request(path: string, parent: AbortSignal, method = 'GET', body?: object, kb?: Library): Promise<unknown> {
    check(id(ownerId));
    const member = kb && kb.role !== 'owner' ? kb.member_id : undefined;
    if (kb && kb.role !== 'owner') check(id(member));
    const multipart = body instanceof FormData;
    const signal = AbortSignal.any([parent, AbortSignal.timeout(multipart ? 60000 : 15000)]);
    const response = await fetch(`${API_BASE_URL}/libraries${path}`, {
      method, signal, cache: 'no-store', mode: 'same-origin', credentials: 'same-origin', redirect: 'error',
      headers: { 'X-Workspace-User': ownerId, ...(member && { 'X-Library-Member': member }),
        ...(body && !multipart && { 'Content-Type': 'application/json' }) },
      body: multipart ? body : body && JSON.stringify(body),
    });
    signal.throwIfAborted();
    if (!response.ok) throw new LibraryError(response.status, response.headers.get('Retry-After'));
    const identity = response.headers.get('X-Workspace-User');
    check(identity === null || identity === ownerId);
    check(response.status === (multipart ? 202 : method === 'POST' ? 201 : method === 'DELETE' ? 204 : 200));
    if (response.status === 204) return undefined;
    const data: unknown = await response.json();
    signal.throwIfAborted();
    return data;
  }

  return {
    async list(signal: AbortSignal) {
      return rows(await request('', signal), 'libraries', library, 'kb_id');
    },
    async create(name: string, signal: AbortSignal) {
      const created = library(await request('', signal, 'POST', { name }));
      check(created.role === 'owner' && created.name === name);
      return created;
    },
    async documents({ kb_id, member_id }: Library, signal: AbortSignal) {
      const data = record(await request(`/${encodeURIComponent(kb_id)}/documents`, signal));
      // The list and the directory are separate authorization snapshots. Only an owner omits the grant.
      if (data.member_id !== member_id) return null;
      return rows(data, 'documents', documentRow, 'document_id', 'version_id');
    },
    async preview(kb: Library, doc: LibraryDocument, signal: AbortSignal, range?: PreviewRange): Promise<LibraryPreview> {
      let path = `/${kb.kb_id}/documents/${doc.document_id}/versions/${doc.version_id}/preview`;
      let requested: PreviewRange | undefined;
      if (range !== undefined) {
        const { char_start, char_end } = range;
        check(Number.isSafeInteger(char_start) && Number.isSafeInteger(char_end) && char_start >= 0 && char_end > char_start);
        requested = { char_start, char_end };
        path += `?char_start=${char_start}&char_end=${char_end}`;
      }
      const data = record(await request(path, signal, 'GET', undefined, kb));
      const { document_id, version_id, filename, sections, truncated } = data;
      check(document_id === doc.document_id && version_id === doc.version_id && filename === doc.filename);
      check(typeof truncated === 'boolean' && Array.isArray(sections));
      const parts = sections.map(section => {
        const { location, text } = record(section);
        check(typeof location === 'string' && location.trim() && typeof text === 'string' && text.trim());
        return { location, text };
      });
      if (requested) {
        check(data.char_start === requested.char_start && data.char_end === requested.char_end && !truncated &&
          parts.length === 1 && Array.from(parts[0].text).length === requested.char_end - requested.char_start);
      }
      return { document_id, version_id, filename, truncated, sections:parts, ...requested };
    },
    async upload(kb: Library, item: Upload, operation: string, retryOf: string | null, signal: AbortSignal) {
      const form = new FormData();
      form.set('file', item.file);
      form.set('operation_id', operation);
      if (item.target) {
        form.set('document_id', item.target.document_id);
        form.set('expected_version', item.target.version_id);
      }
      if (retryOf) form.set('retry_of', retryOf);
      return taskRow(await request(`/${kb.kb_id}/uploads`, signal, 'POST', form, kb));
    },
    async tasks(kb: Library, signal: AbortSignal, operation?: string) {
      const query = operation ? `?operation_id=${encodeURIComponent(operation)}` : '';
      const data = await request(`/${kb.kb_id}/tasks${query}`, signal, 'GET', undefined, kb);
      const tasks = rows(data, 'tasks', taskRow, 'task_id', 'operation_id');
      if (operation) check(tasks.every(task => task.operation_id === operation));
      return tasks;
    },
    async task(kb: Library, taskId: string, signal: AbortSignal) {
      const task = taskRow(await request(`/${kb.kb_id}/tasks/${encodeURIComponent(taskId)}`, signal, 'GET', undefined, kb));
      check(task.task_id === taskId);
      return task;
    },
    async members(kbId: string, signal: AbortSignal) {
      const data = await request(`/${encodeURIComponent(kbId)}/members`, signal);
      const members = rows(data, 'members', member, 'member_id', 'username');
      check(members.some(entry => entry.role === 'owner'));
      return members;
    },
    async save(kbId: string, username: string, role: MemberRole, target: MemberTarget, signal: AbortSignal) {
      check(validMemberTarget(target));
      const body = target.account_id !== undefined
        ? { username, account_id: target.account_id.trim(), role }
        : { username, member_id: target.member_id, role };
      const saved = member(await request(`/${encodeURIComponent(kbId)}/members`, signal, 'PUT', body));
      check(saved.username === username && saved.role === role);
      check(body.member_id === undefined || body.member_id === saved.member_id);
      return saved;
    },
    async remove(kbId: string, memberId: string, signal: AbortSignal) {
      await request(`/${encodeURIComponent(kbId)}/members/${encodeURIComponent(memberId)}`, signal, 'DELETE');
    },
  };
}
