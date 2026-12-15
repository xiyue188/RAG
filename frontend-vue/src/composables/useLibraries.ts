import { reactive, shallowReactive } from 'vue';
import { useLibraryDocuments } from './useLibraryDocuments.ts';
import {
  libraryApi, LibraryError, validLibraryName, validMemberTarget, validUsername,
  type Library, type LibraryDocument, type LibraryMember, type MemberRole, type MemberTarget,
} from '../services/libraries.ts';

type Scope = { kb_id: string; document_ids?: string[] };
type Channel = 'catalog' | 'members';
type Operation = 'refresh' | 'select' | 'create' | 'read' | 'write';
type PendingRequest = { operation: Operation; controller: AbortController; polling: boolean };
const unavailable = '知识库访问权限已变更，请重新选择知识库或返回个人问答。';
const unknown = '暂时无法确认资料范围，请刷新后重新选择知识库。';
const unconfirmed = '写入结果未确认，请先刷新核对。';

function statusOf(error: unknown) {
  return error instanceof LibraryError ? error.status : 0;
}

export function useLibraries(ownerId: string, onInvalid: () => void, onReset: () => void) {
  const api = libraryApi(ownerId);
  const pending = shallowReactive<Partial<Record<Channel, PendingRequest>>>({});
  let disposed = false;
  let creationNotice = '';
  let recheckPending = false;
  const files = useLibraryDocuments(api, {
    current: (): Library | null => state.blocked ? null : state.current,
    documents: (): LibraryDocument[] => state.documents,
    revoke, invalidate, recheck,
  });

  const state = reactive({
    files,
    libraries: [] as Library[], current: null as Library | null,
    documents: [] as LibraryDocument[], selected: undefined as string[] | undefined,
    members: [] as LibraryMember[], error: '', memberError: '', addUnconfirmed: false, blocked: false,
    get busy(): boolean { return !!(pending.catalog || pending.members); },
    get polling(): boolean { return !!pending.catalog?.polling && !pending.members; },
    get scope(): Scope | undefined {
      if (!this.current || this.blocked) return undefined;
      const kb_id = this.current.kb_id;
      return this.selected === undefined ? { kb_id } : { kb_id, document_ids: [...this.selected] };
    },
    refresh, select, restore, create, choose, leave, loadMembers, saveMember, removeMember, revoke, dispose,
  });

  function cancel(channel: Channel) {
    pending[channel]?.controller.abort();
    delete pending[channel];
  }

  // A background permission check must not cancel a member write. Switching libraries cancels both.
  async function run(operation: Operation, work: (signal: AbortSignal) => Promise<boolean>,
                     fail: (status: number) => void, polling = false): Promise<boolean> {
    if (disposed) return false;
    const channel = operation === 'read' || operation === 'write' ? 'members' : 'catalog';
    cancel(channel);
    const controller = new AbortController();
    const { signal } = controller;
    pending[channel] = { operation, controller, polling };
    try {
      const ok = await work(signal);
      // A publication may have committed after a focus check took its snapshot.
      if (channel === 'catalog' && ok && !signal.aborted && recheckPending) {
        recheckPending = false;
        delete pending.catalog;
        return refresh();
      }
      return ok && !signal.aborted;
    } catch (error) {
      if (signal.aborted) return false;
      const status = statusOf(error);
      if (status === 401) invalidate();
      else fail(status);
      return false;
    } finally {
      if (pending[channel]?.controller === controller) delete pending[channel];
    }
  }

  function invalidate() {
    dispose();
    onInvalid();
  }

  function recheck() {
    if (disposed || !state.current || state.blocked) return;
    if (pending.catalog) recheckPending = true;
    else void refresh();
  }

  function clearScope(blocked: boolean, message = '') {
    cancel('members');
    recheckPending = false;
    files.reset();
    state.blocked = blocked;
    state.current = null;
    state.documents = [];
    state.selected = undefined;
    state.members = [];
    state.error = message;
    state.memberError = '';
    state.addUnconfirmed = false;
  }

  function dispose() {
    disposed = true;
    cancel('catalog');
    clearScope(true);
    state.libraries = [];
  }

  function leave() {
    if (disposed) return;
    cancel('catalog');
    const changed = !!state.current || state.blocked;
    clearScope(false);
    if (changed) onReset();
  }

  function blockLibrary(kbId: string | undefined) {
    state.libraries = state.libraries.filter(item => item.kb_id !== kbId);
    clearScope(true, unavailable);
  }

  function revoke() {
    if (disposed) return;
    cancel('catalog');
    blockLibrary(state.current?.kb_id);
    onReset();
  }

  async function refresh(polling = false): Promise<boolean> {
    if (pending.catalog && pending.catalog.operation !== 'refresh') return false;
    const previous = state.current;
    let listed = false;
    let roleChanged = false;
    return run('refresh', async signal => {
      const entries = await api.list(signal);
      signal.throwIfAborted();
      listed = true;
      creationNotice = '';
      state.libraries = entries;
      if (!state.blocked) state.error = '';
      if (!previous) {
        if (state.blocked) state.error = '目录已刷新，请返回知识库重新选择，或继续个人问答。';
        return true;
      }

      const current = entries.find(item => item.kb_id === previous.kb_id);
      if (!current || current.member_id !== previous.member_id) {
        // Keep a new grant in the picker, but never inherit the previous grant's conversation.
        clearScope(true, unavailable);
        onReset();
        return false;
      }
      roleChanged = current.role !== previous.role;
      state.current = current;
      if (roleChanged) {
        files.reset();
        onReset();
      }
      const documents = await api.documents(current, signal);
      signal.throwIfAborted();
      if (documents === null) {
        blockLibrary(current.kb_id);
        if (!roleChanged) onReset();
        return false;
      }
      const versions = new Map(documents.map(doc => [doc.document_id, doc.version_id]));
      const selection = state.selected && new Set(state.selected);
      const changed = (!selection && state.documents.length !== documents.length) ||
        state.documents.some(doc => (!selection || selection.has(doc.document_id)) &&
          versions.get(doc.document_id) !== doc.version_id);
      state.documents = documents;
      files.reconcile();
      if (changed) {
        state.selected = state.selected?.filter(id => versions.has(id));
        if (!roleChanged) onReset();
      }
      return true;
    }, status => {
      if (!listed) state.libraries = [];
      if (status === 403 || status === 404) blockLibrary(previous?.kb_id);
      else clearScope(true, unknown);
      if (previous && !roleChanged) onReset();
    }, polling === true);
  }

  async function open(library: Library, signal: AbortSignal) {
    clearScope(true);
    onReset();
    const documents = await api.documents(library, signal);
    signal.throwIfAborted();
    if (documents === null) {
      blockLibrary(library.kb_id);
      return false;
    }
    state.current = library;
    state.documents = documents;
    state.blocked = false;
    return true;
  }

  // A cancelled history read must leave both the previous library and its selection intact.
  async function restore(scope: Scope, signal: AbortSignal, versions: Record<string,string>, memberId: string | null) {
    try {
      const entries = await api.list(signal);
      const library = entries.find(item => item.kb_id === scope.kb_id);
      if (!library || (library.member_id ?? null) !== memberId || signal.aborted) return false;
      const documents = await api.documents(library, signal);
      if (!documents || signal.aborted || disposed || state.busy) return false;
      const current = new Map(documents.map(doc => [doc.document_id, doc.version_id]));
      const saved = Object.keys(versions);
      if (saved.some(id => current.get(id) !== versions[id]) || (scope.document_ids &&
          (scope.document_ids.length !== saved.length || scope.document_ids.some(id => !Object.hasOwn(versions,id))))) return false;
      const grew = !scope.document_ids && saved.length !== documents.length;
      clearScope(false);
      state.libraries = entries;
      state.current = library;
      state.documents = documents;
      state.selected = grew ? saved : scope.document_ids?.slice();
      onReset();
      return grew ? 'expanded' as const : true;
    } catch (error) {
      if (!signal.aborted && statusOf(error) === 401) invalidate();
      if (!signal.aborted) throw error;
      return false;
    }
  }

  async function select(kbId: string): Promise<boolean> {
    if (disposed) return false;
    if (state.current?.kb_id === kbId) return refresh();
    const library = state.libraries.find(item => item.kb_id === kbId);
    if (!library) {
      revoke();
      return false;
    }
    return run('select', signal => open(library, signal), status => {
      if (status === 403 || status === 404) blockLibrary(kbId);
      else state.error = unknown;
    });
  }

  async function create(name: string): Promise<boolean> {
    if (disposed || pending.catalog?.operation === 'create') return false;
    const title = name.trim();
    if (creationNotice || !validLibraryName(title)) {
      state.error = creationNotice || '名称须为 1 至 80 个字符，不能包含控制字符。';
      return false;
    }
    let created = false;
    return run('create', async signal => {
      // Aborting a POST only stops the browser from waiting. Its transaction may still commit.
      creationNotice = unconfirmed;
      const library = await api.create(title, signal);
      signal.throwIfAborted();
      if (state.libraries.some(item => item.kb_id === library.kb_id)) throw new LibraryError();
      created = true;
      creationNotice = '知识库已创建，资料范围未确认，请刷新后重新选择。';
      state.libraries.push(library);
      if (!await open(library, signal)) return false;
      signal.throwIfAborted();
      creationNotice = '';
      return true;
    }, status => {
      if (!created && [403, 404, 422].includes(status)) {
        creationNotice = '';
        state.error = status === 422 ? '请核对知识库名称。' : '无法创建知识库，请核对权限。';
      } else state.error = creationNotice;
    });
  }

  function choose(ids?: string[]) {
    if (!state.current) return;
    const next = Array.isArray(ids) && ids.length <= 500 ? new Set(ids) : undefined;
    if (ids !== undefined && (!next || next.size !== ids.length ||
        state.documents.filter(doc => next.has(doc.document_id)).length !== next.size)) {
      files.reset();
      state.blocked = true;
      state.error = '资料选择无效，请重新选择本库内最多 500 份资料。';
      onReset();
      return;
    }
    const old = state.selected;
    const same = next ? old?.length === next.size && old.every(id => next.has(id)) : old === undefined;
    if (same && !state.blocked) return;
    state.selected = ids?.slice();
    state.blocked = false;
    state.error = '';
    onReset();
  }

  function memberFailure(status: number) {
    if (status === 403 || status === 404) return revoke();
    state.members = [];
    state.memberError = state.addUnconfirmed ? '添加结果未确认。暂时无法读取成员列表，请重试。' : '暂时无法确认成员列表，请刷新后重试。';
  }

  async function loadMembers(): Promise<boolean> {
    const library = state.current;
    if (state.blocked || library?.role !== 'owner' || pending.members?.operation === 'write') return false;
    return run('read', async signal => {
      const members = await api.members(library.kb_id, signal);
      signal.throwIfAborted();
      state.members = members;
      state.memberError = '';
      state.addUnconfirmed = false;
      return true;
    }, memberFailure);
  }

  async function changeMember(action: 'add' | 'change' | 'remove',
                              write: (kbId: string, signal: AbortSignal) => Promise<void>): Promise<boolean> {
    if (state.blocked || state.current?.role !== 'owner' || pending.members || !state.members.length) return false;
    const kbId = state.current.kb_id;
    let checking = false;
    return run('write', async signal => {
      try {
        await write(kbId, signal);
        signal.throwIfAborted();
        state.memberError = '';
        return true;
      } catch (error) {
        const status = statusOf(error);
        if (signal.aborted || (status !== 409 && status !== 404)) throw error;
        // A write can return 404 for the target account or grant. Only a separate read checks the library.
        checking = true;
        const members = await api.members(kbId, signal);
        signal.throwIfAborted();
        state.members = members;
        state.memberError = status === 409 ? '操作冲突，已刷新成员列表，请核对后重试。'
          : action === 'add' ? '登录名与账号编号不匹配。' : '未找到原授权，请核对最新成员列表。';
        return false;
      }
    }, status => {
      if (checking || status === 403) return memberFailure(status);
      if (status === 422) state.memberError = action === 'add' ? '请核对登录名、账号编号和库内角色。' : '请核对登录名和库内角色。';
      else {
        state.members = [];
        state.addUnconfirmed = action === 'add';
        state.memberError = state.addUnconfirmed ? '添加结果未确认。' : unconfirmed;
      }
    });
  }

  async function saveMember(username: string, role: MemberRole, target: MemberTarget): Promise<boolean> {
    if (state.blocked || state.current?.role !== 'owner' || pending.members || !state.members.length) return false;
    const name = username.trim();
    if (!validUsername(name) || (role !== 'viewer' && role !== 'editor')) {
      state.memberError = '请核对登录名和库内角色。';
      return false;
    }
    const account = name.toLowerCase();
    const existing = state.members.find(entry => entry.username === account);
    // Only a new account may omit the grant. An edit must still match this exact grant.
    if (!validMemberTarget(target) || existing?.role === 'owner' || existing?.member_id !== target.member_id) {
      state.memberError = '请核对账号和当前成员授权。';
      return false;
    }
    return changeMember(existing ? 'change' : 'add', async (kbId, signal) => {
      const saved = await api.save(kbId, account, role, target, signal);
      signal.throwIfAborted();
      if (existing) state.members = state.members.map(entry => entry.member_id === saved.member_id ? saved : entry);
      else {
        if (state.members.some(entry => entry.member_id === saved.member_id)) throw new LibraryError();
        state.members.push(saved);
      }
    });
  }

  async function removeMember(memberId: string): Promise<boolean> {
    if (!memberId || !state.members.some(entry => entry.member_id === memberId)) return false;
    return changeMember('remove', async (kbId, signal) => {
      await api.remove(kbId, memberId, signal);
      signal.throwIfAborted();
      state.members = state.members.filter(entry => entry.member_id !== memberId);
    });
  }

  return state;
}

export type Libraries = ReturnType<typeof useLibraries>;
