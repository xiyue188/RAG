<script setup lang="ts">
import { computed, nextTick, ref, useTemplateRef, watch } from 'vue';
import { Activity, ArrowUp, ArrowUpRight, ChevronDown, LibraryBig, RotateCcw, Square, Waves, X } from 'lucide-vue-next';
import { ANSWER_SOURCE, ANSWER_STATUS } from '../constants';
import { drawTidePlate } from '../assets/tidePlate';
import { jacketId, vPrint } from '../assets/libraryArt';
import { citationNumberFromEvent, renderMarkdown } from '../utils/markdown';
import type { Libraries } from '../composables/useLibraries';
import type { LogEntry, Message } from '../types';
import TideMark from './TideMark.vue';

type Mode = 'read' | 'pair' | 'dev';
const props = defineProps<{
  lib: Libraries; illustrated: boolean; look: 'atlas' | 'pine'; messages: Message[];
  mode: Mode; busy: boolean; enabled: boolean; logs: LogEntry[];
}>();
const draft = defineModel<string>({required:true});
const emit = defineEmits<{send: []; retry: []; stop: []; directory: []; mode: [mode: Mode]}>();
const plate = useTemplateRef<HTMLCanvasElement>('plate');
const input = useTemplateRef<HTMLTextAreaElement>('input');
const thread = useTemplateRef<HTMLElement>('thread');
const scope = useTemplateRef<HTMLDialogElement>('scope');
const active = ref('');
const highlight = ref<number>();
const choice = ref<string[]>([]);
const changed = ref(false);
const selected = computed(() => props.lib.selected?.length ?? props.lib.documents.length);
const empty = computed(() => !props.messages.length);
const answer = computed(() => props.messages.find(m => m.id === active.value) ?? props.messages.at(-1));
const imprint = computed(() => props.lib.current
  ? `${props.lib.current.name} · ${selected.value ? `已选 ${selected.value} 份文档` : '未选文档'}`
  : '个人问答 · 未使用知识库');
const suggestions = computed(() => props.lib.current && selected.value
  ? ['这些资料讨论了哪些核心问题？', '哪些结论有直接的原文依据？', '还有哪些问题无法从资料中确认？']
  : ['如何快速读懂一篇研究论文？', '怎样判断一条信息是否可信？', '怎样梳理两种观点的分歧？']);
watch(plate, canvas => { if (canvas) drawTidePlate(canvas, props.look); }, {flush:'post'});
watch(() => props.messages.length, () => {
  active.value = '';
  highlight.value = undefined;
  nextTick(() => { if (thread.value) thread.value.scrollTop = thread.value.scrollHeight; });
});
watch(() => props.messages.at(-1)?.content, () => {
  const el = thread.value;
  if (el && el.scrollHeight - el.clientHeight - el.scrollTop < 80) nextTick(() => el.scrollTop = el.scrollHeight);
});

function focus() { input.value?.focus({preventScroll:true}); }
function jump(id: string) {
  const index = props.messages.findIndex(m => m.id === id);
  if (index < 0) return;
  active.value = props.messages[index + 1]?.id || '';
  highlight.value = undefined;
  document.getElementById(id)?.scrollIntoView({block:'start'});
}
function reset() {
  scope.value?.close();
  active.value = '';
  highlight.value = undefined;
  choice.value = [];
}
defineExpose({focus, jump, reset});

function send() {
  if (props.enabled && !props.busy && draft.value.trim()) emit('send');
}
function keydown(e: KeyboardEvent) {
  if (e.key !== 'Enter' || e.shiftKey || e.isComposing || e.keyCode === 229) return;
  e.preventDefault();
  send();
}
function pickScope() {
  if (!props.lib.current) return emit('directory');
  choice.value = [...(props.lib.selected ?? props.lib.documents.map(d => d.document_id))];
  changed.value = false;
  scope.value?.showModal();
}
function apply() {
  const ids = choice.value;
  scope.value?.close();
  if (changed.value) props.lib.choose(ids);
}
function inspect(msg: Message, number?: number | null) {
  if (number == null || !msg.citationDetails?.some((c,i) => (c.number ?? i+1) === number)) return;
  active.value = msg.id;
  highlight.value = number;
  emit('mode','pair');
  nextTick(() => document.getElementById(`citation-${number}`)?.scrollIntoView({block:'nearest'}));
}
function jacket(chunkId: string) {
  const doc = props.lib.documents.find(d => chunkId.startsWith(d.version_id + '_chunk_'));
  return doc ? jacketId(doc.document_id) : undefined;
}
</script>

<template>
  <div class="desk" :class="{split: mode !== 'read', filled: !empty}">
    <section class="reading" :class="{empty}">
      <div v-if="empty" class="opening">
        <canvas v-show="illustrated" :key="look" ref="plate" class="frontispiece" width="1080" height="412" aria-hidden="true" />
        <h1>想从资料中了解什么<span>?</span></h1>
        <div class="imprint"><bdi>{{ imprint }}</bdi></div>
      </div>
      <section v-else ref="thread" class="thread" aria-label="问答内容">
        <article v-for="msg in messages" :id="msg.id" :key="msg.id">
          <h2 v-if="msg.role === 'user'">{{ msg.content }}</h2>
          <template v-else>
            <div class="byline"><TideMark /><strong>DeepBlue</strong><i />
              <button v-if="msg.citationDetails?.length" @click="inspect(msg,msg.citationDetails[0].number ?? 1)">{{msg.citationDetails.length}} 条引用</button>
            </div>
            <div class="answer" v-html="renderMarkdown(msg.content, msg.citationDetails?.map((c,i) => c.number ?? i+1))"
              @click="inspect(msg,citationNumberFromEvent($event))" />
            <div class="receipt">
              <span role="status">{{ msg.source ? ANSWER_SOURCE[msg.source] : msg.status && ANSWER_STATUS[msg.status] }}</span>
              <span v-if="msg.failureHint">{{msg.failureHint}}</span>
              <span v-else-if="msg.content && msg.status !== 'complete' && msg.status !== 'streaming'">仅保留已接收片段</span>
              <button v-if="msg.traceId" title="追踪摘要" aria-label="追踪摘要" :aria-expanded="mode === 'dev' && answer === msg"
                @click="active = msg.id; emit('mode','dev')"><Activity /></button>
              <button v-if="msg === messages.at(-1) && !busy && msg.status !== 'complete'" :disabled="!enabled" @click="emit('retry')"><RotateCcw />重新提问</button>
            </div>
          </template>
        </article>
      </section>
      <div class="composer">
        <textarea ref="input" v-model="draft" aria-label="问题" maxlength="500" rows="2" @keydown="keydown"
          :placeholder="!empty ? '继续提问…' : lib.current ? `向${lib.current.name}知识库提问…` : '输入你的问题…'" />
        <div class="tools">
          <button aria-label="资料范围" :title="imprint" :disabled="!enabled" @click="pickScope">
            <LibraryBig /><bdi>{{lib.current ? `${lib.current.name} · ${selected}` : '选择知识库'}}</bdi><ChevronDown />
          </button>
          <span><Waves />智能回答</span>
          <button v-if="busy" class="send" title="停止接收" aria-label="停止接收" @click="emit('stop')"><Square /></button>
          <button v-else class="send" title="发送问题" aria-label="发送问题" :disabled="!draft.trim() || !enabled" @click="send"><ArrowUp /></button>
        </div>
      </div>
      <div v-if="empty" class="prompts" role="group" aria-label="示例问题">
        <button v-for="(text,i) in suggestions" :key="text" @click="draft = text; focus()"><i>{{['I','II','III'][i]}}</i>{{text}}<ArrowUpRight /></button>
      </div>
    </section>
    <aside v-if="mode !== 'read'" aria-label="核对面板">
      <header><h2>{{mode === 'dev' ? '追踪摘要' : '引用来源'}}</h2>
        <button aria-label="返回阅读" title="返回阅读" @click="emit('mode','read')"><X /></button>
      </header>
      <template v-if="answer">
        <p>{{messages.find(m => m.id+'-ai' === answer?.id)?.content}}</p>
        <dl v-if="mode === 'dev'">
          <dt>回答状态</dt><dd>{{answer.status && ANSWER_STATUS[answer.status]}}</dd>
          <dt>资料范围</dt><dd>{{imprint}}</dd>
          <dt>来源</dt><dd>{{answer.source ? ANSWER_SOURCE[answer.source] : '未确认'}}</dd>
          <dt>追踪 ID</dt><dd>{{answer.traceId || '未确认'}}</dd>
          <dt>引用数</dt><dd>{{answer.source ? answer.citationDetails?.length ?? 0 : '未确认'}}</dd>
        </dl>
        <div v-for="(c,i) in answer.citationDetails" :id="`citation-${c.number ?? i+1}`" :key="c.chunkId" class="source" :class="{marked:highlight === (c.number ?? i+1)}">
          <canvas v-if="illustrated && jacket(c.chunkId) !== undefined" v-print="jacket(c.chunkId)!" width="900" height="380" aria-hidden="true" />
          <b>[{{c.number ?? i+1}}] {{c.file}}</b><blockquote>{{c.content}}</blockquote>
          <small v-if="mode === 'dev'">{{c.chunkId}}</small>
        </div>
        <p v-if="mode === 'pair' && !answer.citationDetails?.length">{{answer.source ? '这次回答没有引用片段。' : '尚未确认引用。'}}</p>
        <template v-if="mode === 'dev' && logs.length"><h3>本次对话日志</h3>
          <p v-for="log in logs" :key="log.id">{{log.stage}} · {{log.message}}</p>
        </template>
      </template>
      <p v-else>还没有提问</p>
    </aside>
    <dialog ref="scope" aria-label="资料范围">
      <header><h2>下一问的资料范围</h2><button aria-label="关闭" @click="scope?.close()"><X /></button></header>
      <p>{{lib.current?.name}} · 已发布版本</p>
      <label v-for="doc in lib.documents" :key="doc.document_id"><input v-model="choice" type="checkbox" :value="doc.document_id" @change="changed = true" />{{doc.filename}}</label>
      <p v-if="!lib.documents.length">还没有已发布的文档。</p>
      <footer><button @click="scope?.close(); emit('directory')">知识库管理</button>
        <button :disabled="!enabled" @click="scope?.close(); lib.leave()">不使用知识库</button>
        <button class="primary" :disabled="!enabled" @click="apply">应用范围</button>
      </footer>
    </dialog>
  </div>
</template>

<style scoped src="../styles/reading.css"></style>
