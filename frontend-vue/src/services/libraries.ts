import { API_BASE_URL } from '../constants/index.ts';

export type MemberRole = 'viewer' | 'editor';
export type Library = { kb_id: string; name: string; role: 'owner' | MemberRole; member_id?: string };
export type LibraryDocument = { document_id: string; filename: string; version_id: string; chunk_count: number };
export type LibraryMember = { member_id: string | null; username: string; role: 'owner' | MemberRole };

export class LibraryError extends Error {
  readonly status: number;

  constructor(status = 0) {
    super('知识库请求未确认');
    this.status = status;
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
  async function request(path: string, parent: AbortSignal, method = 'GET', body?: object): Promise<unknown> {
    check(id(ownerId));
    const signal = AbortSignal.any([parent, AbortSignal.timeout(15000)]);
    const response = await fetch(`${API_BASE_URL}/libraries${path}`, {
      method, signal, cache: 'no-store', mode: 'same-origin', credentials: 'same-origin', redirect: 'error',
      headers: { 'X-Workspace-User': ownerId, ...(body && { 'Content-Type': 'application/json' }) },
      body: body && JSON.stringify(body),
    });
    signal.throwIfAborted();
    if (!response.ok) throw new LibraryError(response.status);
    const identity = response.headers.get('X-Workspace-User');
    check(identity === null || identity === ownerId);
    check(response.status === (method === 'POST' ? 201 : method === 'DELETE' ? 204 : 200));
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
    async members(kbId: string, signal: AbortSignal) {
      const data = await request(`/${encodeURIComponent(kbId)}/members`, signal);
      const members = rows(data, 'members', member, 'member_id', 'username');
      check(members.some(entry => entry.role === 'owner'));
      return members;
    },
    async save(kbId: string, username: string, role: MemberRole, memberId: string | undefined, signal: AbortSignal) {
      const body = { username, role, member_id: memberId };
      const saved = member(await request(`/${encodeURIComponent(kbId)}/members`, signal, 'PUT', body));
      check(saved.username === username && saved.role === role);
      check(memberId === undefined || memberId === saved.member_id);
      return saved;
    },
    async remove(kbId: string, memberId: string, signal: AbortSignal) {
      await request(`/${encodeURIComponent(kbId)}/members/${encodeURIComponent(memberId)}`, signal, 'DELETE');
    },
  };
}
