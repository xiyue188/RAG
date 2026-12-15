<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, ref, useTemplateRef, watch } from 'vue';
import { ArrowLeft, BookOpenText, ChevronDown, ChevronRight, CircleAlert, CircleCheck, FileText, FolderOpen,
  MessagesSquare, Plus, RotateCcw, ShieldAlert, ShieldCheck, Upload, X } from 'lucide-vue-next';
import type { Libraries } from '../composables/useLibraries';
import type { LibraryTask } from '../services/libraries';
import { jacketId, vPrint } from '../assets/libraryArt';
import DocumentIntake from './DocumentIntake.vue';
import DocumentTasks from './DocumentTasks.vue';
import DocumentExcerpt from './DocumentExcerpt.vue';
import LibraryDialog from './LibraryDialog.vue';
import LibraryEditor, { type Edit } from './LibraryEditor.vue';
import LibraryPermissions from './LibraryPermissions.vue';

const { lib, illustrated } = defineProps<{ lib: Libraries; illustrated: boolean }>();
const emit = defineEmits<{ ask: [] }>();
const roles = { owner:'所有者', editor:'编辑者', viewer:'阅读者' };
const media = matchMedia('(max-width: 980px)');
const narrow = ref(media.matches);
const showDetail = ref(!media.matches);
const activeId = ref('');
const proofId = ref('');
const tab = ref<'documents' | 'tasks' | 'members'>('documents');
const people = computed(() => tab.value === 'members');
const intake = ref<{ previous?: LibraryTask }>();
const previewOpen = ref(false);
const taskTab = useTemplateRef<HTMLButtonElement>('taskTab');
let directoryScroll = 0;
const switching = ref(false);
const choosing = ref(false);
const rights = ref(false);
const edit = ref<Edit>();
const notice = ref('');
let noticeTimer: number | undefined;
const page = useTemplateRef<HTMLElement>('page');
const back = useTemplateRef<HTMLButtonElement>('back');
const all = useTemplateRef<HTMLInputElement>('all');
const add = useTemplateRef<HTMLButtonElement>('add');
const memberRetry = useTemplateRef<HTMLButtonElement>('memberRetry');
let memberOpener: HTMLElement | undefined;
const switcher = useTemplateRef<HTMLButtonElement>('switcher');
const canvasAvailable = !!document.createElement('canvas').getContext('2d');
const art = computed(() => illustrated && canvasAvailable);
const current = computed(() => lib.blocked ? null : lib.current);
const owner = computed(() => current.value?.role === 'owner');
const writer = computed(() => owner.value || current.value?.role === 'editor');
const docs = computed(() => current.value ? lib.documents : []);
const active = computed(() => activeId.value ? docs.value.find(d => d.document_id === activeId.value) : docs.value[0]);
const detail = computed(() => showDetail.value && tab.value === 'documents' ? active.value : undefined);
const proof = computed(() => art.value && docs.value.find(d => d.document_id === proofId.value));
const selected = computed(() => new Set(lib.selected ?? docs.value.map(d => d.document_id)));
const waiting = computed(() => !current.value && lib.busy);
const failed = computed(() => !choosing.value && (lib.blocked || !!lib.error));

async function retry() {
  // A verified directory grants no scope. Only an explicit choice may end the block.
  choosing.value = false;
  if (await lib.refresh()) choosing.value = lib.blocked;
}

function resize() {
  narrow.value = media.matches;
  showDetail.value = !media.matches;
}
media.addEventListener('change', resize);
onBeforeUnmount(() => {
  lib.files.closePreview();
  media.removeEventListener('change', resize);
  window.clearTimeout(noticeTimer);
});

watch([() => current.value?.kb_id, () => current.value?.member_id, () => current.value?.role, () => lib.blocked], ([id], [previous]) => {
  activeId.value = proofId.value = notice.value = '';
  switching.value = rights.value = choosing.value = false;
  tab.value = 'documents';
  intake.value = undefined;
  directoryScroll = 0;
  edit.value = undefined;
  memberOpener = undefined;
  showDetail.value = !narrow.value;
  if (page.value) page.value.scrollTop = 0;
  if (id && id !== previous) nextTick(() => switcher.value?.focus({ preventScroll:true }));
  if (writer.value) void lib.files.loadTasks();
}, { immediate:true });
watch([() => detail.value?.document_id, () => detail.value?.version_id, () => current.value?.kb_id,
  () => current.value?.member_id, () => current.value?.role], () => {
  previewOpen.value = false;
  if (detail.value) {
    activeId.value = detail.value.document_id;
    void lib.files.read(detail.value);
  }
  else lib.files.closePreview();
}, { immediate:true });
watch(proof, value => { if (!value) proofId.value = ''; });

function select(id: string) {
  choosing.value = false;
  switching.value = false;
  tab.value = 'documents';
  if (id !== current.value?.kb_id) void lib.select(id);
}

function changeTab(next: typeof tab.value) {
  if (tab.value === 'documents') directoryScroll = page.value?.scrollTop ?? 0;
  tab.value = next;
  if (next === 'members') void lib.loadMembers();
  if (next === 'tasks') void lib.files.loadTasks();
  nextTick(() => {
    if (page.value) page.value.scrollTop = next === 'documents' ? directoryScroll : 0;
  });
}

function submitted() {
  intake.value = undefined;
  changeTab('tasks');
  nextTick(() => taskTab.value?.focus({ preventScroll:true }));
}

function inspect(task: LibraryTask) {
  if (lib.busy) return;
  const doc = docs.value.find(d => d.document_id === task.document_id && d.version_id === task.version_id);
  if (!doc) return;
  changeTab('documents');
  read(doc.document_id, true);
  if (!narrow.value) focusRow(doc.document_id, true);
}

function create() {
  switching.value = false;
  edit.value = { kind:'create' };
}

function closeEditor() {
  const opener = memberOpener;
  memberOpener = undefined;
  edit.value = undefined;
  nextTick(() => {
    if (!people.value || !owner.value) return;
    const target = opener?.isConnected ? opener : memberRetry.value ?? add.value;
    target?.focus({ preventScroll:true });
  });
}

function saved(message: string) {
  if (edit.value?.kind === 'remove') memberOpener = undefined;
  closeEditor();
  notice.value = message;
  window.clearTimeout(noticeTimer);
  noticeTimer = window.setTimeout(() => { notice.value = ''; }, 2300);
  if (!people.value) nextTick(() => switcher.value?.focus({ preventScroll:true }));
}

async function refreshMembers() {
  const ok = await lib.loadMembers();
  if (!people.value || !owner.value) return;
  if (ok) saved('已刷新成员列表');
  else memberRetry.value?.focus();
}

function openMember(member: Libraries['members'][number], event: Event) {
  if (!owner.value || !member.member_id || member.role === 'owner') return;
  notice.value = '';
  memberOpener = event.currentTarget as HTMLElement;
  const control = memberOpener instanceof HTMLSelectElement ? memberOpener : undefined;
  const role = control?.value ?? member.role;
  if (control) {
    control.value = member.role;
    control.focus({ preventScroll:true });
  }
  if (role !== 'editor' && role !== 'viewer') return;
  edit.value = { kind:control ? 'change' : 'remove', id:member.member_id,
    username:member.username, from:member.role, role };
}

function toggle(id: string) {
  const next = new Set(selected.value);
  if (next.has(id)) next.delete(id);
  else next.add(id);
  // An explicit list stays a snapshot even when it contains every currently published document.
  lib.choose([...next]);
}

let revealOnReturn = false;
function read(id: string, fromTask = false) {
  revealOnReturn = fromTask && narrow.value;
  activeId.value = id;
  showDetail.value = true;
  if (narrow.value) nextTick(() => back.value?.focus());
}

function focusRow(id: string, reveal: boolean) {
  nextTick(() => {
    const row = page.value?.querySelector<HTMLButtonElement>(`.read-doc[data-id="${CSS.escape(id)}"]`);
    row?.focus({ preventScroll:true });
    if (reveal) row?.scrollIntoView({ block:'nearest' });
  });
}

function closeDetail() {
  if (!detail.value) return;
  const id = detail.value.document_id;
  showDetail.value = false;
  focusRow(id, revealOnReturn);
  revealOnReturn = false;
}
</script>

<template>
  <div class="library-directory" @keydown.esc="closeDetail">
    <section v-if="!current" class="page">
      <div v-if="waiting" class="message" role="status" aria-busy="true">
        <div class="progress"></div><h2>正在加载知识库</h2>
      </div>
      <div v-else-if="failed" class="message" role="alert">
        <component :is="lib.blocked ? ShieldAlert : CircleAlert" :size="30" />
        <h2>{{ lib.blocked ? '无法访问此知识库' : '知识库加载失败' }}</h2>
        <p class="body">{{ lib.error || '请返回查看当前可用的知识库。' }}</p>
        <div class="actions">
          <button v-if="lib.blocked" class="btn" @click="retry">返回知识库</button>
          <button class="primary" @click="retry"><RotateCcw :size="17" />重试</button>
        </div>
      </div>
      <div v-else-if="!lib.libraries.length && !lib.blocked" class="message" role="status">
        <div v-if="art" class="frontispiece" aria-hidden="true">
          <canvas v-print="'atlas'" width="1080" height="412" />
          <canvas v-print="'pine'" width="1080" height="412" />
        </div>
        <h2>还没有知识库</h2>
        <button class="primary" @click="create"><Plus :size="17" />新建知识库</button>
      </div>
      <div v-else class="container library-picker">
        <div class="title row spread">
          <h1>{{ lib.blocked ? '切换知识库' : '我的知识库' }}</h1>
          <button v-if="lib.blocked" class="btn" @click="lib.leave()">不使用知识库</button>
          <button v-else class="primary" @click="create"><Plus :size="17" />新建知识库</button>
        </div>
        <div v-if="!lib.libraries.length" class="message" role="status">
          <FolderOpen :size="30" /><h2>暂无可用知识库</h2>
          <button class="link" @click="retry"><RotateCcw :size="17" />重试</button>
        </div>
        <button v-for="kb in lib.libraries" :key="kb.kb_id" class="kb" @click="select(kb.kb_id)">
          <FolderOpen :size="17" /><span class="grow">{{ kb.name }}</span><small>{{ roles[kb.role] }}</small>
        </button>
      </div>
    </section>
    <div v-else class="workspace" :class="{solo:!people && !detail, people}">
      <section v-show="!narrow || !detail" ref="page" class="page">
        <div class="container">
          <div class="title row spread">
            <div>
              <div class="row">
                <h1>{{ current.name }}</h1>
                <button ref="switcher" class="tool" title="切换知识库" aria-label="切换知识库" aria-haspopup="dialog" @click="switching=true"><ChevronDown :size="17" /></button>
              </div>
              <p>{{ roles[current.role] }} · {{ docs.length }} 份文档<template v-if="owner && lib.members.length"> · {{ lib.members.length }} 位成员</template></p>
            </div>
            <button v-if="people && owner" ref="add" class="primary" aria-haspopup="dialog" :disabled="lib.busy || !lib.members.length"
              @click="notice=''; edit={kind:'add'}"><Plus :size="17" />添加成员</button>
            <div v-else class="actions">
              <button :class="writer ? 'btn' : 'primary'" :disabled="lib.busy" @click="emit('ask')"><MessagesSquare :size="17" />进入问答</button>
              <button v-if="writer" class="primary" :disabled="lib.busy || lib.files.sending" @click="intake={}"><Upload :size="17" />上传文档</button>
            </div>
          </div>
          <div class="tabs" role="group" aria-label="知识库内容">
            <button :aria-pressed="tab==='documents'" @click="changeTab('documents')">文档</button>
            <button v-if="writer" ref="taskTab" :aria-pressed="tab==='tasks'" @click="changeTab('tasks')">处理记录<span v-if="lib.files.tasks.length" class="count" aria-hidden="true">{{ lib.files.tasks.length }}</span></button>
            <button v-if="owner" :aria-pressed="people" @click="changeTab('members')">成员</button>
            <button v-else @click="rights=true">我的权限<ShieldCheck :size="15" /></button>
          </div>
          <section v-if="people && owner" aria-label="本库成员">
            <div v-if="lib.memberError && !lib.members.length" role="alert">{{ lib.memberError }}
              <button ref="memberRetry" class="link" :disabled="lib.busy" @click="refreshMembers"><RotateCcw :size="15" />刷新核对</button>
            </div>
            <div v-else-if="!lib.members.length" class="message" role="status" aria-busy="true">
              <div class="progress"></div><h2>正在加载成员</h2>
            </div>
            <div v-for="member in lib.members" :key="member.member_id ?? 'owner'" class="member entry">
              <span class="avatar" aria-hidden="true">{{ member.username[0] }}</span>
              <span class="grow"><b>{{ member.username }}{{ member.role === 'owner' ? '（我）' : '' }}</b></span>
              <small v-if="member.role === 'owner' || !member.member_id" class="owner-role"><ShieldCheck :size="16" />所有者</small>
              <template v-else>
                <select class="field" :value="member.role" :aria-label="`${member.username} 的角色`" :disabled="lib.busy" @change="openMember(member,$event)">
                  <option value="viewer">阅读者</option><option value="editor">编辑者</option>
                </select>
                <button class="link" :disabled="lib.busy" :aria-label="`移除 ${member.username}`" @click="openMember(member,$event)">移除</button>
              </template>
            </div>
          </section>
          <DocumentTasks v-else-if="tab==='tasks' && writer" :lib="lib" @inspect="inspect" @retry="intake={previous:$event}" @directory="changeTab('documents')" />
          <div v-else-if="!docs.length" class="message" role="status">
            <FolderOpen :size="30" /><h2>暂无已发布文档</h2><p class="body">当前问答没有库内依据。</p>
          </div>
          <template v-else>
            <div class="selection">
              <label class="row"><input ref="all" type="checkbox" :checked="selected.size === docs.length"
                :indeterminate="selected.size > 0 && selected.size < docs.length" @change="lib.choose(all?.checked ? undefined : [])" />全选</label>
              <span class="rule"></span>
              <span role="status">{{ selected.size ? `已选 ${selected.size} / ${docs.length} 份` : '未选文档 · 无文档依据' }}</span>
              <button class="link" :disabled="!selected.size" @click="lib.choose([]); all?.focus({preventScroll:true})">清空</button>
            </div>
            <section class="catalogue entries" aria-label="已发布文档">
              <div v-for="doc in docs" :key="doc.document_id" class="entry">
                <label class="pick"><input type="checkbox" :value="doc.document_id" :aria-label="`选择 ${doc.filename}`"
                  :checked="selected.has(doc.document_id)" @change="toggle(doc.document_id)" /></label>
                <button v-if="art" class="jacket-action" title="预览封皮" :aria-label="`预览装饰封皮，${doc.filename}`" @click="proofId=doc.document_id">
                  <span class="book" aria-hidden="true"><canvas v-print="jacketId(doc.document_id)" width="900" height="380" /></span>
                </button>
                <FileText v-else :size="21" class="file-glyph" />
                <button class="read-doc" :aria-current="detail?.document_id === doc.document_id" :data-id="doc.document_id" @click="read(doc.document_id)">
                  <span class="grow"><b>{{ doc.filename }}</b><span class="meta" :title="doc.version_id">版本 {{ doc.version_id.slice(0,8) }} · {{ doc.chunk_count }} 个片段</span></span>
                  <span class="state good"><CircleCheck :size="14" />已发布</span><ChevronRight :size="16" />
                </button>
              </div>
            </section>
          </template>
        </div>
      </section>
      <aside v-if="people && owner" class="inspector">
        <div class="detail">
          <div class="row spread"><h2>角色与权限</h2><canvas v-if="art" v-print="'wave'" class="chapter-art" width="252" height="156" aria-hidden="true" /></div>
          <LibraryPermissions :role="current.role" />
        </div>
      </aside>
      <aside v-else-if="detail" :key="detail.version_id" class="inspector" aria-label="文档详情">
        <div class="detail">
          <div class="row spread">
            <h2>文档详情</h2>
            <button v-if="narrow" ref="back" class="link" @click="closeDetail"><ArrowLeft :size="17" />返回目录</button>
            <button v-else class="tool" title="关闭文档详情" aria-label="关闭文档详情" @click="closeDetail"><X :size="17" /></button>
          </div>
          <div class="folio">
            <button v-if="art" class="jacket-action" title="预览封皮" :aria-label="`预览装饰封皮，${detail.filename}`" @click="proofId=detail.document_id">
              <span class="book" aria-hidden="true"><canvas v-print="jacketId(detail.document_id)" width="900" height="380" /></span>
            </button>
            <DocumentExcerpt :doc="detail" :files="lib.files" compact />
          </div>
          <div class="preview-line">
            <button class="link" @click="previewOpen=true; lib.files.read(detail)"><BookOpenText :size="16" />查看原文</button>
            <small :title="detail.version_id"><CircleCheck :size="14" />当前版本 · {{ detail.version_id.slice(0,8) }}</small>
          </div>
          <label class="include row"><input type="checkbox" :value="detail.document_id" :checked="selected.has(detail.document_id)" @change="toggle(detail.document_id)" />用于本次问答</label>
        </div>
      </aside>
    </div>

    <DocumentIntake v-if="intake && writer" :lib="lib" :previous="intake.previous" :illustrated="art" @close="intake=undefined" @submitted="submitted" />
    <LibraryDialog v-else-if="previewOpen && detail" title="原文预览" wide @close="previewOpen=false">
      <DocumentExcerpt :doc="detail" :files="lib.files" />
      <div class="actions"><button class="btn" @click="previewOpen=false">返回详情</button></div>
    </LibraryDialog>
    <LibraryDialog v-else-if="switching && current" title="切换知识库" @close="switching=false">
      <div class="library-picker">
        <button v-for="kb in lib.libraries" :key="kb.kb_id" class="kb" :aria-current="current.kb_id===kb.kb_id" :disabled="lib.busy" @click="select(kb.kb_id)">
          <FolderOpen :size="17" /><span class="grow">{{ kb.name }}</span><small>{{ roles[kb.role] }}</small>
        </button>
        <button class="btn create" :disabled="lib.busy" @click="create"><Plus :size="17" />新建知识库</button>
        <button class="link create" @click="lib.leave()">不使用知识库</button>
      </div>
    </LibraryDialog>
    <LibraryDialog v-else-if="rights && current" title="我的权限" @close="rights=false">
      <LibraryPermissions :role="current.role" />
    </LibraryDialog>
    <LibraryDialog v-else-if="proof" title="封皮预览" wide @close="proofId=''">
      <div class="proof">
        <span class="book" aria-hidden="true"><canvas v-print="jacketId(proof.document_id)" width="900" height="380" /></span>
        <p class="body">{{ proof.filename }}</p>
      </div>
    </LibraryDialog>
    <LibraryEditor v-else-if="edit && (edit.kind==='create' || owner)" :lib="lib" :edit="edit" @close="closeEditor" @saved="saved" />
    <div v-if="notice" class="notice" role="status">{{ notice }}</div>
  </div>
</template>

<style scoped src="../styles/library.css"></style>
<style scoped>
.title .btn { min-height:37px; color:var(--blue); }
.tabs .count { font:italic 14px Georgia,serif; color:var(--brass); }
.preview-line,.preview-line small { display:flex; align-items:center; gap:6px; }
.preview-line { justify-content:space-between; flex-wrap:wrap; margin-top:6px; font-size:13px; }
button:focus-visible,input:focus-visible { outline:2px solid var(--blue); outline-offset:2px; }
@media(max-width:700px), (min-width:981px) and (max-width:1220px) {
  .workspace .title { align-items:start; flex-direction:column; gap:15px; }
}
@media(max-width:520px) {
  .title .btn { padding-inline:10px; font-size:13px; }
  .container>.tabs { gap:14px; }
  .container>.tabs button { font-size:13px; gap:4px; }
}
</style>
