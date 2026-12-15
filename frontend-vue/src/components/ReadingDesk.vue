<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, ref, useTemplateRef, watch } from 'vue';
import { Activity, ArrowUp, ArrowUpRight, ChevronDown, LibraryBig, RotateCcw, Square, X } from 'lucide-vue-next';
import { ANSWER_SOURCE, ANSWER_STATUS } from '../constants';
import { drawTidePlate } from '../assets/tidePlate';
import AnswerBody from './AnswerBody.vue';
import type { Libraries } from '../composables/useLibraries';
import type { Message, SourcePolicy } from '../types';
import SourceReader from './SourceReader.vue';
import AnswerAnalysis from './AnswerAnalysis.vue';

type Mode = 'read' | 'pair' | 'dev';
const props = defineProps<{
  lib: Libraries; illustrated: boolean; look: 'atlas' | 'pine'; messages: Message[];
  mode: Mode; busy: boolean; enabled: boolean; ownerId: string; readOnly: boolean;
}>();
const draft = defineModel<string>({required:true});
const policy = defineModel<SourcePolicy>('policy',{required:true});
const emit = defineEmits<{
  send: []; retry: []; stop: []; directory: []; mode: [mode: Mode]; fresh: []; invalid: []; revoked: [];
  evidence: [answer: Message, retry?: boolean];
}>();
const plate = useTemplateRef<HTMLCanvasElement>('plate');
const input = useTemplateRef<HTMLTextAreaElement>('input');
const thread = useTemplateRef<HTMLElement>('thread');
const panel = useTemplateRef<HTMLElement>('panel');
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
const observer = new IntersectionObserver(entries => {
  for (const entry of entries) {
    if (!entry.isIntersecting) continue;
    const msg = props.messages.find(item => item.id === entry.target.id);
    if (msg?.role === 'ai') emit('evidence',msg);
    observer.unobserve(entry.target);
  }
});
onBeforeUnmount(() => observer.disconnect());
watch(() => props.messages.at(-1)?.id, () => {
  active.value = '';
  highlight.value = undefined;
  observer.disconnect();
  nextTick(() => {
    const el = thread.value;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
    el.querySelectorAll('article.response').forEach(item => observer.observe(item));
  });
}, {immediate:true});
watch([answer, () => props.mode], ([msg,mode]) => {
  if (mode !== 'read' && msg) emit('evidence',msg);
  if (panel.value) panel.value.scrollTop = 0;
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
  nextTick(() => { if (panel.value) panel.value.scrollTop = 0; });
}
</script>

<template>
  <div class="desk" :class="{split: mode !== 'read', filled: !empty}">
    <section class="reading" :class="{empty}">
      <div v-if="empty" class="opening">
        <canvas v-show="illustrated" :key="look" ref="plate" class="frontispiece" width="1080" height="412" aria-hidden="true" />
        <h1>想从资料中了解什么<span>?</span></h1>
      </div>
      <section v-else ref="thread" class="thread" aria-label="问答内容">
        <article v-for="msg in messages" :id="msg.id" :key="msg.id" :class="{response:msg.role === 'ai'}">
          <h2 v-if="msg.role === 'user'">{{ msg.content }}</h2>
          <template v-else>
            <AnswerBody :message="msg" @inspect="inspect(msg,$event)" />
            <div class="receipt">
              <button v-if="msg.citationDetails?.length && msg.evidence" class="references"
                @click="inspect(msg,msg.citationDetails[0].number)">{{msg.citationDetails.length}} 条引用</button>
              <span v-else role="status">{{ msg.source ? ANSWER_SOURCE[msg.source] : msg.status && ANSWER_STATUS[msg.status] }}</span>
              <span v-if="msg.failureHint">{{msg.failureHint}}</span>
              <span v-else-if="msg.content && msg.status !== 'complete' && msg.status !== 'streaming'">仅保留已接收片段</span>
              <button v-if="msg.traceId" title="追踪摘要" aria-label="追踪摘要" :aria-expanded="mode === 'dev' && answer === msg"
                @click="active = msg.id; emit('mode','dev')"><Activity /></button>
              <button v-if="msg === messages.at(-1) && !busy && msg.status !== 'complete'" :disabled="!enabled" @click="emit('retry')"><RotateCcw />重新提问</button>
            </div>
          </template>
        </article>
      </section>
      <div v-if="readOnly" class="changed-scope" role="status">知识库已有新增资料<button @click="emit('fresh')">用当前全库新建对话</button></div>
      <div v-else class="composer">
        <textarea ref="input" v-model="draft" aria-label="问题" maxlength="500" rows="2" @keydown="keydown"
          :placeholder="!empty ? '继续提问…' : lib.current ? `向${lib.current.name}知识库提问…` : '输入你的问题…'" />
        <div class="tools">
          <button aria-label="资料范围" :title="imprint" :disabled="!enabled" @click="pickScope">
            <LibraryBig /><bdi>{{lib.current ? `${lib.current.name} · ${selected}` : '选择知识库'}}</bdi><ChevronDown />
          </button>
          <label v-if="lib.current" class="strategy">
            <select v-model="policy" aria-label="回答策略" title="下一问的回答策略" :disabled="!enabled">
              <option value="smart">智能回答</option><option value="strict">严格回答</option>
            </select><ChevronDown />
          </label>
          <button v-if="busy" class="send" title="停止接收" aria-label="停止接收" @click="emit('stop')"><Square /></button>
          <button v-else class="send" title="发送问题" aria-label="发送问题" :disabled="!draft.trim() || !enabled" @click="send"><ArrowUp /></button>
        </div>
      </div>
      <div v-if="empty" class="prompts" role="group" aria-label="示例问题">
        <button v-for="(text,i) in suggestions" :key="text" @click="draft = text; focus()"><i>{{['I','II','III'][i]}}</i>{{text}}<ArrowUpRight /></button>
      </div>
    </section>
    <aside v-if="mode !== 'read'" ref="panel" aria-label="核对面板">
      <header><h2>{{mode === 'dev' ? '回答分析' : '引用原文'}}</h2>
        <button aria-label="返回阅读" title="返回阅读" @click="emit('mode','read')"><X /></button>
      </header>
      <template v-if="answer">
        <AnswerAnalysis v-if="mode === 'dev'" :key="answer.id" :answer="answer" :imprint="imprint" />
        <SourceReader v-else-if="answer.evidence && answer.citationDetails?.length" :key="answer.id"
          :owner-id="ownerId" :lib="lib" :citations="answer.citationDetails" :illustrated="illustrated" :selected="highlight"
          @select="highlight = $event" @invalid="emit('invalid')" @revoked="emit('revoked')" />
        <p v-else-if="answer.replayStatus === 'loading'" role="status">正在读取引用…</p>
        <p v-else-if="answer.replayStatus === 'corrupt'">证据记录损坏</p>
        <p v-else-if="answer.replayStatus === 'not_recorded'">未保存证据</p>
        <p v-else-if="answer.replayStatus !== 'error'">{{answer.source ? '本次回答没有引用' : '引用尚未确认'}}</p>
        <button v-if="answer.replayStatus === 'error'" @click="emit('evidence',answer,true)"><RotateCcw />重新读取证据</button>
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
