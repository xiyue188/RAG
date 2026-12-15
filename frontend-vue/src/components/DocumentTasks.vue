<script setup lang="ts">
import { computed } from 'vue';
import { ChevronRight, CircleAlert, CircleCheck, Files, FileText, RotateCcw } from 'lucide-vue-next';
import type { Libraries } from '../composables/useLibraries';
import { sizeLabel, type Job } from '../composables/useLibraryDocuments';
import type { LibraryTask } from '../services/libraries';

const { lib } = defineProps<{ lib: Libraries }>();
const emit = defineEmits<{ inspect: [task: LibraryTask]; retry: [task: LibraryTask]; directory: [] }>();
const labels = { sending:'正在上传', pending:'排队中', running:'处理中', done:'已发布',
  error:'处理失败', rejected:'未受理', unknown:'结果未确认' };
const stages = { parsing:'解析中', chunking:'分块中', embedding:'向量化中', storing:'写入中' };
function label(job: Job) {
  return job.status === 'running' && job.stage ? stages[job.stage] : labels[job.status];
}
const documents = computed(() => new Map(lib.documents.map(doc => [doc.filename, doc])));
const waiting = (job: Job) => ['sending','pending','running'].includes(job.status);
function current(job: Job) {
  if (lib.busy) return false;
  const doc = documents.value.get(job.filename);
  return doc?.document_id === job.document_id && doc?.version_id === job.version_id;
}
function canRetry(job: LibraryTask) {
  const doc = documents.value.get(job.filename);
  return (doc?.document_id ?? null) === job.document_id && (doc?.version_id ?? null) === job.expected_version;
}
function result(job: Job) {
  const doc = documents.value.get(job.filename);
  if (job.status === 'done') {
    const state = lib.busy ? '正在核对目录' : current(job) ? '当前版本' : doc ? '已被替换' : '当前不可用';
    return `${job.version_id?.slice(0,8)} · ${state}`;
  }
  if (job.status === 'unknown') return '回执中断，请核对本次任务。';
  const version = doc ? `当前可用 ${doc.version_id.slice(0,8)}` : '尚未发布';
  return job.error ? `${job.error} · ${version}` : version;
}
</script>

<template>
  <section class="registry" aria-label="我的处理记录">
    <p v-if="lib.files.taskError" role="alert">{{ lib.files.taskError }}
      <button class="link" @click="lib.files.loadTasks()"><RotateCcw :size="15" />刷新核对</button>
    </p>
    <div v-else-if="!lib.files.tasks.length" class="empty" role="status">
      <Files :size="30" />{{ lib.files.checking ? '正在加载处理记录…' : '还没有处理记录' }}
    </div>
    <div aria-live="polite">
      <article v-for="job in lib.files.tasks" :key="job.operation_id" class="job">
        <div class="row"><FileText :size="19" />
          <div><b>{{ job.filename }}</b>
            <small :title="job.task_id ?? job.operation_id">
              #{{ (job.task_id ?? job.operation_id).slice(0,8) }} · {{ sizeLabel(job.size_bytes) }} · {{ job.expected_version ? `替换 ${job.expected_version.slice(0,8)}` : '新增' }}
              <template v-if="job.retry_of"> · 重试 #{{ job.retry_of.slice(0,8) }}</template>
            </small>
          </div>
        </div>
        <div class="result">
          <span class="state" :class="{good:job.status==='done', waiting:waiting(job)}">
            <component :is="job.status==='done' ? CircleCheck : waiting(job) ? Files : CircleAlert" :size="16" />{{ label(job) }}
          </span>
          <progress v-if="waiting(job)" :aria-label="label(job)" />
          <small :title="job.version_id ?? undefined">{{ result(job) }}</small>
        </div>
        <button v-if="job.status==='done' && current(job)" class="link" @click="emit('inspect',job)">查看文档<ChevronRight :size="15" /></button>
        <button v-else-if="job.status==='error' && canRetry(job)" class="btn" :disabled="lib.busy || lib.files.sending" @click="emit('retry',job)"><RotateCcw :size="15" />重试</button>
        <button v-else-if="job.status==='unknown'" class="btn" :disabled="lib.files.checking" @click="lib.files.check(job)"><RotateCcw :size="15" />核对结果</button>
        <button v-else-if="!waiting(job) && !lib.busy" class="link" @click="emit('directory')">核对目录</button>
      </article>
    </div>
  </section>
</template>

<style scoped src="../styles/documents.css"></style>
<style scoped>
.empty { display:grid; justify-items:center; gap:14px; padding:64px 0; color:var(--spine); font:550 22px/1.55 var(--title-face); }
.job { display:grid; grid-template-columns:minmax(0,1.3fr) minmax(0,1fr) auto; align-items:center; gap:16px; padding:22px 4px; border-bottom:1px solid var(--line); }
.row { display:flex; gap:10px; align-items:start; }
.row svg { margin-top:3px; color:var(--rail-ink); }
.row>div { min-width:0; }
progress { display:block; height:4px; max-width:100%; width:125px; margin:8px 0; accent-color:var(--blue); }
.state { display:flex; align-items:center; gap:6px; color:var(--amber); }
.good { color:var(--teal); }
.waiting { color:var(--blue); }
small { display:block; margin-top:5px; line-height:1.65; }
.job button { min-width:90px; justify-self:end; font-size:13px; }
@media(max-width:700px), (min-width:981px) and (max-width:1220px) {
  .job { grid-template-columns:minmax(0,1fr) auto; padding:16px 1px; gap:9px; }
  .row { grid-column:1/-1; }
  .result { padding-left:28px; }
  .job button { min-width:0; }
}
</style>
