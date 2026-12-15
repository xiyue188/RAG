<script setup lang="ts">
import { ref, useTemplateRef } from 'vue';
import { Copy } from 'lucide-vue-next';
import LibraryDialog from './LibraryDialog.vue';

defineProps<{ username: string; accountId: string }>();
defineEmits<{ close: [] }>();
const login = useTemplateRef<HTMLElement>('login');
const number = useTemplateRef<HTMLElement>('number');
const status = ref('');
const failed = ref(false);
let attempt = 0;

async function copy(target: HTMLElement | null) {
  if (!target) return;
  const current = ++attempt;
  status.value = '';
  try {
    await navigator.clipboard.writeText(target.textContent!);
    if (current !== attempt || !target.isConnected) return;
    failed.value = false;
    status.value = target === number.value ? '账号编号已复制。' : '登录名已复制。';
  } catch {
    if (current !== attempt || !target.isConnected) return;
    window.getSelection()?.selectAllChildren(target);
    failed.value = true;
    status.value = '复制失败，请手动复制。';
  }
}
</script>

<template>
  <LibraryDialog title="我的账号" @close="$emit('close')">
    <dl>
      <dt>登录名</dt>
      <dd><code id="my-name" ref="login">{{ username }}</code>
        <button type="button" aria-label="复制登录名" @click="copy(login)"><Copy :size="16" />复制</button>
      </dd>
      <dt>账号编号</dt>
      <dd><code id="my-id" ref="number">{{ accountId }}</code>
        <button type="button" aria-label="复制账号编号" @click="copy(number)"><Copy :size="16" />复制</button>
      </dd>
    </dl>
    <p role="status" :class="{ failed }">{{ status }}</p>
  </LibraryDialog>
</template>

<style scoped>
dt { font-weight:550; margin-bottom:6px; }
dd { display:flex; align-items:center; gap:12px; }
dd + dt { margin-top:18px; }
code { font:15px/24px Consolas,monospace; overflow-wrap:anywhere; user-select:all; }
button { display:flex; align-items:center; flex:none; gap:7px; margin-left:auto; padding:6px 8px; color:var(--blue); border-radius:6px; }
button:hover { background:var(--soft); }
[role=status]:not(:empty) { margin-top:14px; color:var(--teal); }
[role=status].failed:not(:empty) { color:var(--amber); }
</style>
