<script setup lang="ts">
import { computed, nextTick, ref, useTemplateRef, watch } from 'vue';
import { RotateCcw } from 'lucide-vue-next';
import { jacketId, vPrint } from '../assets/libraryArt';
import type { Libraries } from '../composables/useLibraries';
import { useSourceReader } from '../composables/useSourceReader';
import type { CitationDetail } from '../types';

const props = defineProps<{
  ownerId: string; lib: Libraries; citations: CitationDetail[]; selected?: number; illustrated: boolean;
}>();
const emit = defineEmits<{ select: [number: number]; invalid: []; revoked: [] }>();
const { rows, active, state, retry, rechecking } = useSourceReader(props, event => {
  if (event === 'invalid') emit('invalid');
  else emit('revoked');
});
const ordered = computed(() => {
  const current = active.value;
  if (!current || !rows.value.length) return [];
  return [current, ...rows.value.filter(row => row.number !== current.number)];
});
const reader = useTemplateRef<HTMLElement>('reader');
const minHeight = ref<string>();
const waiting = computed(() => rechecking.value || state.value.status === 'loading');
// Measure before Vue removes the protected DOM. Keep only the height through the fresh read.
watch(waiting, pending => {
  minHeight.value = pending && reader.value ? `${reader.value.getBoundingClientRect().height}px` : undefined;
});

async function pick(number: number) {
  emit('select', number);
  await nextTick();
  if (active.value?.number === number) reader.value?.querySelector<HTMLElement>('.title')?.focus();
}
</script>

<template>
  <div ref="reader" class="reader" :aria-busy="waiting" :style="{ minHeight }">
    <p v-if="rechecking" role="status">正在核对权限…</p>
    <p v-else-if="state.status === 'denied'" role="alert">来源当前不可访问。</p>
    <p v-else-if="!ordered.length && citations.length" role="status">无法定位原文。</p>
    <div v-for="(row, index) in ordered" :id="`citation-${row.number}`" :key="row.number" class="source">
      <template v-if="index === 0">
        <div class="title" tabindex="-1">
          <span>{{ row.number }}</span><bdi>{{ row.doc.filename }}</bdi>
          <canvas v-if="illustrated" v-print="jacketId(row.doc.document_id)" width="900" height="380" aria-hidden="true" />
        </div>
        <blockquote v-if="state.status === 'ready'">{{ state.text }}</blockquote>
        <p v-else-if="state.status === 'loading'" role="status">正在读取原文…</p>
        <p v-else-if="state.status === 'error'" role="alert">暂时无法读取原文。
          <button type="button" class="retry" @click="retry"><RotateCcw :size="15" aria-hidden="true" />重试</button>
        </p>
        <p v-else role="status">无法定位原文。</p>
      </template>
      <button v-else type="button" class="pick" @click="pick(row.number)">
        <span>{{ row.number }}</span><bdi>{{ row.doc.filename }}</bdi>
      </button>
    </div>
  </div>
</template>

<style scoped>
.reader { display:flow-root; color:var(--text); overflow-wrap:anywhere; font-size:14px; }
.source + .source { border-top:1px solid var(--line); }
.title, button { display:flex; align-items:center; gap:10px; width:100%; min-height:44px; text-align:left; }
.title { color:var(--spine); font:600 17px/1.5 var(--title-face); }
span { flex:none; min-width:24px; padding:0 4px; text-align:center; font:600 13px/24px sans-serif;
  font-variant-numeric:tabular-nums; border-radius:5px; color:var(--blue); background:var(--wash); }
.title span { background:var(--blue); color:var(--page); }
bdi { min-width:0; }
canvas { flex:none; width:min(26%,88px); height:auto; margin-left:auto; border-radius:3px; }
blockquote { margin:12px 0 20px; padding:14px 16px; background:var(--page); border-left:2px solid var(--brass);
  font-size:var(--copy,15px); line-height:1.87; white-space:pre-wrap; }
[data-look=pine] blockquote { font-family:'Songti SC','SimSun',serif; line-height:2; }
button { padding:9px 0; color:inherit; background:none; cursor:pointer; }
button:hover { color:var(--blue); background:var(--soft); }
button:focus-visible { outline:2px solid var(--blue); outline-offset:2px; }
p { margin:12px 0 18px; color:var(--muted); }
[role=alert] { color:var(--amber); }
.retry { display:inline-flex; gap:5px; width:auto; min-height:36px; padding:5px 8px; color:var(--blue); }
@media(max-width:520px), (min-width:981px) and (max-width:1100px) {
  .title { font-size:16px; }
  blockquote { padding:12px; }
}
</style>
