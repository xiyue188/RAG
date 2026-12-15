<script setup lang="ts">
import { computed } from 'vue';
import { RotateCcw } from 'lucide-vue-next';
import type { Libraries } from '../composables/useLibraries';
import type { LibraryDocument } from '../services/libraries';

const { doc, files, compact } = defineProps<{ doc: LibraryDocument; files: Libraries['files']; compact?: boolean }>();
const preview = computed(() => files.preview?.document_id === doc.document_id && files.preview.version_id === doc.version_id
  ? files.preview : null);
const sections = computed(() => compact ? preview.value?.sections.slice(0, 1) : preview.value?.sections);
</script>

<template>
  <article class="paper" :class="{compact}" :aria-busy="files.reading">
    <h3>{{ doc.filename }}</h3>
    <div class="meta">
      <span :title="doc.version_id">版本 {{ compact ? doc.version_id.slice(0,8) : doc.version_id }}</span>
      <span v-if="preview">{{ compact || preview.truncated ? '提取文本 · 节选' : '提取文本' }}</span>
    </div>
    <p v-if="files.reading" role="status">正在读取原文…</p>
    <p v-else-if="files.previewError" role="alert">{{ files.previewError }}
      <button class="link" @click="files.read(doc)"><RotateCcw :size="15" />重试</button>
    </p>
    <p v-else-if="!sections?.length" role="status">暂无可核对的原文。</p>
    <template v-for="(section,i) in sections" v-else :key="i">
      <h4>{{ section.location }}</h4>
      <p>{{ compact && section.text.length > 300 ? section.text.slice(0,300) + '…' : section.text }}</p>
    </template>
  </article>
</template>

<style scoped>
.paper { padding:2px 6px 6px; color:var(--text); font-size:var(--copy); line-height:1.87; overflow-wrap:anywhere; }
.compact { padding:20px 22px 24px; }
h3 { margin:0; font:600 20px/1.55 var(--title-face); color:var(--spine); }
.compact h3 { font-size:17px; }
.meta { display:flex; flex-wrap:wrap; gap:6px; justify-content:space-between; font-size:12px; color:var(--muted); margin:5px 0 19px; padding-bottom:15px; border-bottom:1px solid var(--hairline); }
h4 { font-weight:600; color:var(--spine); margin:0 0 7px; }
p { white-space:pre-wrap; margin:0 0 16px; }
.compact p { margin:0; }
[data-look=pine] p { font-family:'Songti SC','SimSun',serif; line-height:2; }
[role=alert] { color:var(--amber); }
.link { color:var(--blue); font-size:14px; display:inline-flex; align-items:center; gap:5px; }
@media(max-width:520px), (min-width:981px) and (max-width:1100px) { .compact { padding:16px; } }
</style>
