<script lang="ts">
import type { Libraries } from '../composables/useLibraries';
type Role = 'viewer' | 'editor';
export type Edit = { kind: 'create' | 'add' } | {
  kind: 'change' | 'remove'; id: string; username: string; from: Role; role: Role;
};
</script>

<script setup lang="ts">
import { computed, ref } from 'vue';
import { RotateCcw } from 'lucide-vue-next';
import LibraryDialog from './LibraryDialog.vue';

const { lib, edit } = defineProps<{ lib: Libraries; edit: Edit }>();
const emit = defineEmits<{ close: []; saved: [message: string] }>();
const titles = { create:'新建知识库', add:'添加成员', change:'更改成员角色', remove:'移除成员' };
const commands = { create:'创建', add:'添加', change:'确认更改', remove:'确认移除' };
const receipts = { create:'知识库已创建', add:'已添加成员', change:'角色已更新', remove:'成员访问权限已撤销' };
const roles = { viewer:'阅读者', editor:'编辑者' };
const value = ref('');
const role = ref<Role>('viewer');
const error = ref('');
const pending = ref(false);
const checkFirst = ref(false);
const busy = computed(() => pending.value || lib.busy);
const stale = computed(() => {
  const change = edit;
  if (!('id' in change)) return false;
  return !lib.members.some(m => m.member_id === change.id && m.username === change.username && m.role === change.from);
});

async function verify() {
  if (busy.value) return;
  pending.value = true;
  try {
    const create = edit.kind === 'create';
    const ok = await (create ? lib.refresh() : lib.loadMembers());
    if (!ok) {
      error.value = (create ? lib.error : lib.memberError) || '暂时无法核对，请重试。';
      return;
    }
    checkFirst.value = false;
    if (create && lib.libraries.some(kb => kb.name === value.value.trim() && kb.role === 'owner')) {
      error.value = '已有同名知识库，请返回目录核对。';
    } else error.value = '已刷新，请核对后再提交。';
  } finally { pending.value = false; }
}

async function save() {
  if (busy.value || checkFirst.value || stale.value) return;
  const text = value.value.trim();
  if (edit.kind === 'create') {
    if (!text || Array.from(text).length > 80) {
      error.value = '名称须为 1 至 80 个字符。';
      return;
    }
  } else if (lib.current?.role !== 'owner' || lib.blocked) return;
  if (edit.kind === 'add') {
    if (!text) { error.value = '请输入用户名。'; return; }
    const existing = lib.members.find(m => m.username.toLowerCase() === text.toLowerCase());
    if (existing) {
      error.value = existing.role === 'owner' ? '你已是所有者，无法重复添加自己。' : '该账号已是成员。可在成员页调整角色。';
      return;
    }
  }
  pending.value = true;
  error.value = '';
  try {
    let ok: boolean;
    switch (edit.kind) {
      case 'create': ok = await lib.create(text); break;
      case 'add': ok = await lib.saveMember(text, role.value); break;
      case 'change': ok = await lib.saveMember(edit.username, edit.role, edit.id); break;
      case 'remove': ok = await lib.removeMember(edit.id); break;
    }
    if (ok) emit('saved', receipts[edit.kind]);
    else {
      error.value = (edit.kind === 'create' ? lib.error : lib.memberError) || '写入结果未确认，请先刷新核对。';
      checkFirst.value = /未确认|无法确认/.test(error.value);
    }
  } finally { pending.value = false; }
}
</script>

<template>
  <LibraryDialog :title="titles[edit.kind]" @close="emit('close')">
    <form novalidate :aria-busy="pending" @submit.prevent="save" @keydown.enter="($event.isComposing || $event.keyCode === 229) && $event.preventDefault()">
      <template v-if="edit.kind === 'create'">
        <label for="library-name">知识库名称</label>
        <input id="library-name" v-model="value" class="field" autofocus autocomplete="off" placeholder="例如，海岸调查笔记" :disabled="busy || checkFirst" />
        <p class="note">1 至 80 个字符。创建后你将成为所有者。</p>
      </template>
      <template v-else-if="edit.kind === 'add'">
        <label for="library-username">用户名</label>
        <input id="library-username" v-model="value" class="field" autofocus autocomplete="off" autocapitalize="none" placeholder="输入已有账号的准确用户名" :disabled="busy || checkFirst" />
        <p class="note">添加后对方可立即访问本库。</p>
        <label for="library-role">库内角色</label>
        <select id="library-role" v-model="role" class="field" :disabled="busy || checkFirst">
          <option v-for="(label, key) in roles" :key="key" :value="key">{{ label }}</option>
        </select>
      </template>
      <p v-else-if="edit.kind === 'change'" class="body">将 <b>{{ edit.username }}</b> 的角色从{{ roles[edit.from] }}改为{{ roles[edit.role] }}？</p>
      <p v-else-if="edit.kind === 'remove'" class="body">将 <b>{{ edit.username }}</b> 移出「{{ lib.current?.name }}」？对方将立即失去访问权，关联问答和引用也将隐藏。重新添加不会恢复旧授权。</p>
      <p role="alert">{{ stale && !checkFirst && !pending ? '成员授权已变更，请返回重新核对。' : error }}</p>
      <button v-if="checkFirst" type="button" class="link" :disabled="busy" @click="verify"><RotateCcw :size="15" />刷新核对</button>
      <div class="actions">
        <button type="button" :autofocus="'id' in edit" @click="emit('close')">取消</button>
        <button class="primary" :class="{remove:edit.kind === 'remove'}" type="submit" :disabled="busy || stale || checkFirst">{{ commands[edit.kind] }}</button>
      </div>
    </form>
  </LibraryDialog>
</template>

<style scoped>
label { font-weight:550; display:block; margin:0 0 6px; }
.field { font:inherit; color:inherit; min-width:0; width:100%; border:1px solid var(--rule); background:var(--page); border-radius:8px; padding:9px 11px; }
:focus-visible { outline:2px solid var(--blue); outline-offset:1px; }
.note { margin:6px 0 16px; color:var(--muted); font-size:13px; line-height:1.7; }
.body { color:var(--text); font-size:var(--copy); line-height:1.87; }
[data-look=pine] .body { font-family:'Songti SC','SimSun',serif; line-height:2; }
[role=alert]:not(:empty) { color:var(--amber); margin-top:13px; }
.actions { display:flex; gap:10px; justify-content:end; margin-top:22px; }
.actions button { border:1px solid var(--rule); min-width:75px; min-height:34px; padding:6px 12px; line-height:1.4; border-radius:6px; font-weight:500; }
.actions button:hover { color:var(--blue); background:var(--soft); }
.actions .primary { background:var(--blue); color:white; border:0; }
.actions .remove { background:var(--amber); }
.actions .primary:hover { background:var(--spine); color:white; }
.link { color:var(--blue); display:inline-flex; align-items:center; gap:7px; padding:4px 0; }
button:disabled { cursor:default; opacity:.5; }
</style>
