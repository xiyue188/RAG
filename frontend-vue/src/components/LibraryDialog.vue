<script setup lang="ts">
import { onBeforeUnmount, onMounted, useTemplateRef } from 'vue';
import { X } from 'lucide-vue-next';

defineProps<{ title: string; wide?: boolean }>();
const emit = defineEmits<{ close: [] }>();
const box = useTemplateRef<HTMLDialogElement>('box');

onMounted(() => box.value?.showModal());
onBeforeUnmount(() => box.value?.close());

// The workspace closes native dialogs when workspace visibility changes.
function nativeClose() {
  if (box.value?.isConnected && !box.value.open) emit('close');
}

function backdrop(event: MouseEvent) {
  const rect = box.value!.getBoundingClientRect();
  if (event.clientX < rect.left || event.clientX > rect.right ||
      event.clientY < rect.top || event.clientY > rect.bottom) emit('close');
}
</script>

<template>
  <dialog ref="box" :class="{ sheet: wide }" aria-labelledby="library-dialog-title"
    @close="nativeClose" @cancel.prevent="emit('close')" @click.self="backdrop" @keydown.esc.stop>
    <div class="bar">
      <h2 id="library-dialog-title">{{ title }}</h2>
      <button type="button" aria-label="关闭" title="关闭" @click="emit('close')"><X :size="17" /></button>
    </div>
    <div class="inside"><slot /></div>
  </dialog>
</template>

<style scoped>
dialog { color:var(--ink); border:0; border-radius:8px; background:var(--page); width:min(calc(100% - 30px),480px); padding:0; margin:auto; box-shadow:0 14px 46px #0002; max-height:85dvh; overscroll-behavior:contain; }
dialog::backdrop { background:#1a263e40; }
dialog.sheet { width:min(calc(100% - 30px),655px); }
.bar { display:flex; align-items:center; justify-content:space-between; border-bottom:1px solid var(--line); height:56px; padding:0 18px 0 23px; }
h2 { font:600 18px/1.5 var(--title-face); color:var(--spine); }
button { display:grid; place-items:center; color:var(--muted); width:30px; height:30px; border-radius:6px; }
button:hover { background:var(--soft); color:var(--blue); }
button:focus-visible { outline:2px solid var(--blue); outline-offset:2px; }
.inside { padding:22px 24px 24px; }
@media (max-width:520px) {
  .inside { padding:16px; }
  .bar { padding-inline:16px 9px; }
  h2 { font-size:16px; }
}
@media (prefers-reduced-motion:no-preference) {
  dialog[open] { animation:appear .16s ease-out; }
  @keyframes appear { from { opacity:.55; transform:translateY(3px); } }
}
</style>
