<script setup lang="ts">
import { onBeforeUnmount, onMounted, watch } from 'vue';
import IdentityShell from './components/IdentityShell.vue';
import WorkspaceView from './WorkspaceView.vue';
import AccountWorkspace from './AccountWorkspace.vue';
import { createIdentity, LOGOUT_PENDING } from './composables/useIdentity';

let storage: Storage | undefined;
try { storage = window.localStorage; } catch { /* Storage can be disabled. */ }
const channel = typeof BroadcastChannel === 'function' ? new BroadcastChannel('dbb.identity') : null;
const auth = createIdentity(storage, () => channel?.postMessage('changed'));
const { phase, user, notice, error } = auth;
const listener = new AbortController();
let timer: number;
watch([auth.deadline, phase], ([until, state], _, cleanup) => {
  if (!until || state !== 'private') return;
  const expiry = window.setTimeout(() => void auth.verify(true), Math.max(0, until - Date.now()));
  cleanup(() => window.clearTimeout(expiry));
});

onMounted(() => {
  const { signal } = listener;
  channel?.addEventListener('message', auth.changed, { signal });
  window.addEventListener('storage', event => {
    if (event.key === LOGOUT_PENDING) auth.changed();
  }, { signal });
  window.addEventListener('pagehide', () => {
    if (phase.value === 'private' || phase.value === 'checking') auth.invalidate();
  }, { signal });
  window.addEventListener('pageshow', event => {
    if (event.persisted && phase.value !== 'local') void auth.start();
  }, { signal });
  const verifyVisible = () => {
    if (!document.hidden && phase.value === 'private') void auth.verify(true);
  };
  document.addEventListener('visibilitychange', verifyVisible, { signal });
  window.addEventListener('focus', verifyVisible, { signal });
  timer = window.setInterval(() => {
    if (!document.hidden && phase.value === 'private') void auth.verify();
  }, 60000);
  void auth.start();
});

onBeforeUnmount(() => {
  listener.abort();
  channel?.close();
  window.clearInterval(timer);
});
</script>

<template>
  <WorkspaceView v-if="phase === 'local'" />
  <IdentityShell v-else :phase="phase" :username="user?.username ?? ''" :notice="notice" :error="error"
    @login="auth.login" @logout="auth.logout" @retry="auth.retry">
    <template #workbench="ui">
      <AccountWorkspace v-if="user" :key="user.id" :owner-id="user.id" :username="user.username"
        :visible="phase === 'private'" :look="ui.look" :illustrated="ui.illustrated"
        @palette="ui.appearance" @logout="ui.logout" @invalid="auth.invalidate" @unavailable="auth.unavailable" />
    </template>
  </IdentityShell>
</template>
