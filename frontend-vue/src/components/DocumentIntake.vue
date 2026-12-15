<script setup lang="ts">
import { computed, nextTick, ref, useTemplateRef, watch } from 'vue';
import { FileText, LibraryBig, Upload, X } from 'lucide-vue-next';
import { vPrint } from '../assets/libraryArt';
import { sizeLabel } from '../composables/useLibraryDocuments';
import type { Libraries } from '../composables/useLibraries';
import type { LibraryTask, Upload as FileUpload } from '../services/libraries';
import LibraryDialog from './LibraryDialog.vue';

const { lib, previous, illustrated } = defineProps<{ lib: Libraries; previous?: LibraryTask; illustrated: boolean }>();
const emit = defineEmits<{ close: []; submitted: [] }>();
const input = useTemplateRef<HTMLInputElement>('input');
const drop = useTemplateRef<HTMLButtonElement>('drop');
const dragging = ref(false);
const items = ref<(FileUpload & { key: number; confirmed: boolean })[]>([]);
let serial = 0;
let pickerSnapshot: Libraries['documents'] | undefined;
const issues = computed(() => {
  const names = new Set<string>();
  return items.value.map(item => {
    if (names.has(item.file.name)) return '本批已有同名文件，请移除或改名';
    names.add(item.file.name);
    return lib.files.issue(item, previous);
  });
});
const ready = computed(() => !lib.busy && !lib.files.sending && items.value.length > 0 &&
  (!previous || items.value.length === 1) && items.value.every((item,i) => !issues.value[i] && (!item.target || item.confirmed)));

function chooseFiles() {
  pickerSnapshot = lib.documents;
  input.value?.click();
}

// A native chooser can return focus before it delivers its files. The workspace closes
// dialogs during verification; only a fresh directory in this same mounted grant may reopen it.
function resumePicker() {
  const dialog = input.value?.closest('dialog');
  if (!pickerSnapshot || pickerSnapshot === lib.documents || !dialog || dialog.open || lib.busy) return;
  requestAnimationFrame(() => {
    if (!dialog.isConnected || dialog.open || dialog.closest('[inert]') || lib.busy || lib.blocked) return;
    pickerSnapshot = undefined;
    dialog.showModal();
  });
}
watch(() => lib.busy, resumePicker);

function close() {
  if (pickerSnapshot && input.value?.closest('dialog')?.open === false) resumePicker();
  else emit('close');
}

function pickerFinished() {
  if (input.value?.closest('dialog')?.open) pickerSnapshot = undefined;
}

function pick(files?: FileList | null) {
  dragging.value = false;
  if (!files?.length) return;
  if (previous) items.value = [];
  for (const file of files) {
    const target = lib.documents.find(d => d.filename === file.name);
    items.value.push({ key:++serial, file, target, confirmed:false });
  }
  if (input.value) input.value.value = '';
}

function remove(index: number) {
  items.value.splice(index,1);
  nextTick(() => drop.value?.focus({ preventScroll:true }));
}

function submit() {
  if (!ready.value) return;
  void lib.files.submit(items.value, previous);
  emit('submitted');
}
</script>

<template>
  <LibraryDialog :title="previous ? '重新提交文档' : '上传文档'" wide @close="close">
    <div class="intake">
      <div class="dest"><LibraryBig :size="17" /><b>{{ lib.current?.name }}</b></div>
      <p v-if="previous" class="note">{{ previous.filename }} · 重试 #{{ previous.task_id.slice(0,8) }}</p>
      <input ref="input" type="file" :multiple="!previous" accept=".pdf,.docx,.md,.txt" hidden
        @change="pick(input?.files); pickerFinished()" @cancel.stop="pickerFinished" />
      <button ref="drop" class="drop" :class="{drag:dragging}" autofocus @click="chooseFiles"
        @dragover.prevent="dragging=true" @dragleave="dragging=false" @drop.prevent="pick($event.dataTransfer?.files)">
        <canvas v-if="illustrated" v-print="'wave'" width="252" height="156" aria-hidden="true" />
        <strong><Upload :size="17" />选择文件或拖到这里</strong>
        <small>PDF、DOCX、MD、TXT · 每份最多 10 MiB</small>
      </button>
      <p class="note">PDF 每页需有文字层，MD 和 TXT 使用 UTF-8。</p>
      <section aria-live="polite">
        <div v-for="(item,i) in items" :key="item.key" class="incoming">
          <FileText :size="20" />
          <div class="grow">
            <b>{{ item.file.name }}</b>
            <small>{{ item.file.name.split('.').pop()?.toUpperCase() }} · {{ sizeLabel(item.file.size) }}</small>
            <p v-if="issues[i]" class="issue">{{ issues[i] }}</p>
            <label v-else-if="item.target"><input v-model="item.confirmed" type="checkbox" />
              <span :title="item.target.version_id">确认替换当前版本 {{ item.target.version_id.slice(0,8) }} · 发布成功前仍使用旧版</span>
            </label>
          </div>
          <button class="tool" aria-label="移除文件" title="移除文件" @click="remove(i)"><X :size="17" /></button>
        </div>
      </section>
      <p v-if="previous && items.length > 1" role="alert">重试只能选择一份文件。</p>
      <div class="actions">
        <small v-if="items.length">{{ items.length }} 份文件</small>
        <button class="btn" @click="emit('close')">取消</button>
        <button class="primary" :disabled="!ready" @click="submit">{{ previous ? '确认重试' : '开始处理' }}</button>
      </div>
    </div>
  </LibraryDialog>
</template>

<style scoped src="../styles/documents.css"></style>
<style scoped>
.dest,.drop strong,.incoming,.actions { display:flex; align-items:center; gap:9px; }
.dest { margin-bottom:15px; color:var(--rail-ink); }
.drop { width:100%; min-height:150px; flex-direction:column; border:1px dashed var(--rule); background:var(--sheet); padding:16px; text-align:center; }
.drop:hover,.drop.drag { border-color:var(--blue); background:var(--soft); }
.drop canvas { width:70px; height:auto; margin-block:-4px 1px; }
.drop strong { color:var(--blue); font-size:15px; }
.note { margin:12px 0; font-size:13px; color:var(--muted); }
.actions { padding-top:14px; border-top:1px solid var(--line); margin-top:14px; flex-wrap:wrap; justify-content:end; }
.actions small { margin-right:auto; }
.incoming { padding:14px 0; align-items:flex-start; border-bottom:1px solid var(--line); }
.incoming>svg { margin-top:4px; color:var(--rail-ink); }
.incoming:last-child { border:0; }
.grow { min-width:0; flex:1; }
.incoming small { display:block; margin-top:2px; }
.incoming label { cursor:pointer; display:flex; gap:8px; margin:10px 0 3px; align-items:flex-start; font-size:13px; color:var(--amber); }
.incoming input { margin-top:2px; accent-color:var(--blue); width:16px; height:16px; flex:none; }
.tool { flex:none; width:30px; height:30px; color:var(--muted); }
@media(max-width:520px) {
  .drop { min-height:128px; padding:9px; }
  .drop small { max-width:200px; }
  .incoming { gap:7px; }
  .actions small { width:100%; }
}
</style>
