import { createApp, h, reactive } from 'vue';
import IdentityShell from '../src/components/IdentityShell.vue';
import '../src/style.css';

const state = reactive({ phase: 'checking', username: '', notice: '', error: '' });
const events = [];
window.fixture = { state, events, mounts: 0 };

const Workspace = {
  setup() {
    window.fixture.mounts++;
    return () => h('div', { id: 'private-content', style: { height: '100%' } }, [
      h('button', { id: 'slot-button' }, '私人工作区'),
      h('input', { id: 'draft' }),
    ]);
  },
};

createApp({
  render: () => h(IdentityShell, {
    ...state,
    onLogin(username, password) {
      events.push(['login', username, password === ' synthetic phrase ']);
      state.phase = 'signing-in';
    },
    onLogout() {
      events.push(['logout']);
      state.phase = 'signing-out';
    },
    onRetry() { events.push(['retry']); },
  }, { default: () => h(Workspace) }),
}).mount('#app');
