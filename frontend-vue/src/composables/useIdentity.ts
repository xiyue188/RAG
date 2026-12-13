import { ref, shallowRef } from 'vue';
import { API_BASE_URL } from '../constants/index.ts';

type Phase = 'checking' | 'local' | 'login' | 'signing-in' | 'private' | 'signing-out' | 'locked' | 'unavailable';
type User = { id: string; username: string; role: 'user' | 'admin' };
type Store = Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>;
export const LOGOUT_PENDING = 'dbb.logout-pending';

function request(action: 'login' | 'logout' | 'me' | 'mode', init?: RequestInit) {
  return fetch(`${API_BASE_URL}/auth/${action}`, {
    cache: 'no-store', credentials: 'same-origin', redirect: 'error', signal: AbortSignal.timeout(15000), ...init,
  });
}

async function profile(response: Response): Promise<User | null> {
  if (response.status === 401) return null;
  if (response.status !== 200) throw new Error('Identity unavailable');
  const { id, username, role } = await response.json();
  if (typeof id !== 'string' || !id.trim() || typeof username !== 'string' || !username.trim() ||
      (role !== 'user' && role !== 'admin')) throw new Error('Invalid profile');
  return { id, username, role };
}

export function createIdentity(storage?: Store, notify: () => void = () => {}) {
  const phase = ref<Phase>('checking');
  const user = shallowRef<User | null>(null);
  const notice = ref(''), error = ref('');
  let generation = 0;
  let leaving = '';
  const deadline = ref(0);
  let verifying: number | undefined;

  async function readCurrent(id: number) {
    const started = Date.now();
    const response = await request('me');
    const current = await profile(response);
    const remaining = Number(response.headers.get('X-Session-Remaining-Ms') ?? 60000);
    if (current && id === generation) {
      if (!Number.isFinite(remaining) || remaining <= 0) return null;
      deadline.value = started + remaining;
      if (deadline.value <= Date.now()) return null;
    }
    return current;
  }

  function pending() {
    try { return storage?.getItem(LOGOUT_PENDING) || leaving; } catch { return leaving; }
  }

  function close(next: Phase, message = '') {
    ++generation;
    deadline.value = 0;
    user.value = null;
    notice.value = message;
    error.value = '';
    phase.value = next;
  }

  function invalidate() {
    if (pending()) close('locked');
    else close('login', '登录已过期，请重新登录。');
  }

  function unavailable() {
    if (pending()) return close('locked');
    ++generation;
    phase.value = 'unavailable';
    notice.value = '请检查连接后重试。';
  }

  function accept(id: number, current: User | null) {
    if (id !== generation) return;
    if (pending()) return close('locked');
    if (!current) return close('login');
    user.value = current;
    phase.value = 'private';
  }

  async function start() {
    if (pending()) return close('locked');
    close('checking');
    const id = generation;
    try {
      const response = await request('mode');
      const mode = response.status === 200 && (await response.json()).mode;
      if (id !== generation) return;
      if (pending()) return close('locked');
      if (mode === 'local') return close('local');
      if (mode !== 'account') return unavailable();
      accept(id, await readCurrent(id));
    } catch { if (id === generation) unavailable(); }
  }

  async function login(username: string, password: string) {
    if (phase.value !== 'login') return;
    if (pending()) return close('locked');
    close('signing-in');
    const id = generation;
    try {
      const response = await request('login', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username: username.trim(), password }),
      });
      if (id !== generation) return;
      if (response.status !== 200 && response.status !== 409) {
        close('login');
        error.value = [401, 422].includes(response.status) ? '账号或密码有误，请重新输入。'
          : response.status === 403 ? '当前访问地址不受信任，请联系管理员。' : '登录服务暂不可用，请稍后重试。';
        return;
      }
      const issued = response.status === 200 ? await profile(response) : null;
      const current = await readCurrent(id);
      if (id !== generation) return;
      if (!current || (issued && issued.id !== current.id)) return invalidate();
      if (current.username !== username.trim().toLowerCase()) {
        return close('login', '这台设备已登录其他账号。请先在原标签页退出。');
      }
      accept(id, current);
      if (issued) notify();
    } catch {
      if (id !== generation) return;
      close('login');
      error.value = '未能确认登录，请检查连接后重试。';
    }
  }

  async function verify(mask = false) {
    if (!user.value) return;
    if (pending()) return close('locked');
    if (mask) phase.value = 'checking';
    if (verifying === generation) return;
    const id = generation;
    verifying = id;
    try {
      const result = await readCurrent(id);
      if (id !== generation) return;
      if (!result || result.id !== user.value?.id) return invalidate();
      accept(id, result);
    } catch { if (id === generation) unavailable(); }
    finally { if (verifying === id) verifying = undefined; }
  }

  async function logout() {
    if (phase.value !== 'private' && phase.value !== 'locked') return;
    // The marker is a write precondition only. It never grants access or holds a credential.
    leaving = pending() || user.value?.id || '';
    if (!leaving) return start();
    close('signing-out');
    const id = generation;
    try { storage?.setItem(LOGOUT_PENDING, leaving); } catch { /* Memory-only lock. */ }
    notify();
    try {
      const response = await request('logout', { method: 'POST', headers: { 'X-Workspace-User': leaving } });
      if (id !== generation) return;
      if (response.status !== 204 && response.status !== 409) return close('locked');
      if (pending() === leaving) storage?.removeItem(LOGOUT_PENDING);
      leaving = '';
      close('login', response.status === 204 ? '已退出登录。' : '当前账号已变更，请重新确认登录。');
      notify();
    } catch { if (id === generation) close('locked'); }
  }

  function changed() {
    if (phase.value === 'signing-out' || phase.value === 'local') return;
    leaving = '';
    if (pending()) return close('locked');
    close('login', '登录状态已变更，请重新确认登录。');
  }

  const retry = () => phase.value === 'locked' ? logout() : user.value ? verify(true) : start();
  return { phase, user, notice, error, deadline, start, login, logout, verify, changed, invalidate, unavailable, retry };
}
