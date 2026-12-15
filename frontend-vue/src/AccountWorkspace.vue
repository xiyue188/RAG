<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, useTemplateRef, watch } from 'vue';
import { AlignLeft, ChevronRight, CodeXml, Columns2, LibraryBig, LogOut, MessagesSquare, Palette, PanelLeftClose,
  PanelLeftOpen, Plus, Search, X } from 'lucide-vue-next';
import TideMark from './components/TideMark.vue';
import AccountProfile from './components/AccountProfile.vue';
import LibraryDirectory from './components/LibraryDirectory.vue';
import ReadingDesk from './components/ReadingDesk.vue';
import { useChat } from './composables/useChat';
import { useChatHistory } from './composables/useChatHistory';
import { useLibraries } from './composables/useLibraries';
import type { LogEntry, SourcePolicy } from './types';

const props = defineProps<{
  ownerId: string; username: string; visible: boolean; look: 'atlas' | 'pine'; illustrated: boolean;
}>();
const emit = defineEmits<{ invalid: []; unavailable: []; palette: []; logout: [] }>();
const directory = ref(false);
const profile = ref(false);
const modes = [
  { id: 'read', label: '阅读', icon: AlignLeft }, { id: 'pair', label: '对照', icon: Columns2 },
  { id: 'dev', label: '分析', icon: CodeXml },
] as const;
const mode = ref<typeof modes[number]['id']>('read');
const logs = ref<LogEntry[]>([]);
const draft = ref('');
const policy = ref<SourcePolicy>('smart');
let generation = 0;
const invalid = () => emit('invalid');
const lib = useLibraries(props.ownerId, invalid, reset);
const chat = useChat(logs, undefined, {
  ownerId: props.ownerId, getScope: () => lib.scope, onInvalid: invalid,
  getPolicy: () => policy.value,
  recheckScope: () => verifyScope(),
  onRevoked: () => lib.revoke(), onUnavailable: () => { generation++; emit('unavailable'); },
});
const { messages, lastAnswer, isThinking, currentSessionId } = chat;
const history = useChatHistory(props.ownerId,chat,lib,invalid,reset);
const { sessions, next, listing, listError, opening, error:historyError, readOnly } = history;
const questions = computed(() => messages.value.filter(m => m.role === 'user'));
const search = useTemplateRef<HTMLDialogElement>('search');
const term = ref('');
const desk = useTemplateRef<InstanceType<typeof ReadingDesk>>('desk');
const rail = useTemplateRef<HTMLElement>('rail');
const openRail = useTemplateRef<HTMLButtonElement>('openRail');
const media = window.matchMedia('(max-width: 780px)');
const mobile = ref(media.matches);
const expanded = ref(!media.matches);
const drawer = computed(() => mobile.value && expanded.value);
type ScopeCheck = 'navigation' | 'protected';
const scopeCheck = ref<ScopeCheck>();
const rechecking = computed(() => !!scopeCheck.value);
const maskScope = computed(() => scopeCheck.value === 'protected');
const canAsk = computed(() => props.visible && !lib.blocked && !lib.busy && !rechecking.value && !opening.value && !readOnly.value);

function reset() {
  generation++;
  history.clearEvidence();
  policy.value = 'smart';
  chat.clearChat();
  draft.value = term.value = '';
  search.value?.close();
  desk.value?.reset();
}

function fold() {
  expanded.value = !expanded.value;
  nextTick(() => expanded.value ? rail.value?.querySelector('button')?.focus() : openRail.value?.focus());
}

function resize() {
  mobile.value = media.matches;
  expanded.value = !mobile.value;
}

// Focus and recovery share the final verdict. A focus change during a read still requires a fresh read.
let verification: Promise<boolean> | undefined;
let checkAgain = false;
const disposed = ref(false);
function verifyScope(kind: ScopeCheck = 'protected'): Promise<boolean> {
  if (disposed.value) return Promise.resolve(false);
  // Focus or recovery can upgrade an in-flight navigation until the final verdict.
  if (!maskScope.value) scopeCheck.value = kind;
  if (maskScope.value) search.value?.close();
  if (verification) {
    checkAgain = true;
    return verification;
  }
  verification = checkScope();
  return verification;
}

async function checkScope() {
  try {
    do {
      while (!disposed.value && (lib.busy || !props.visible)) {
        await new Promise<void>(resolve => {
          watch(() => disposed.value || (!lib.busy && props.visible), () => resolve(),
            { flush: 'sync', once: true });
        });
      }
      if (disposed.value) return false;
      checkAgain = false;
      const ok = await lib.refresh();
      if (!checkAgain && props.visible) return ok && !lib.blocked && !disposed.value;
    } while (!disposed.value);
    return false;
  } finally {
    verification = undefined;
    scopeCheck.value = undefined;
  }
}

async function navigate(toDirectory: boolean, fresh = false) {
  history.cancelOpen();
  if (mobile.value) expanded.value = false;
  if (fresh) {
    if (readOnly.value) lib.choose();
    reset();
  }
  if (toDirectory || lib.blocked) {
    directory.value = true;
    if (!lib.busy) await lib.refresh();
  } else {
    if (fresh || mobile.value) mode.value = 'read';
    if (lib.current && !await verifyScope('navigation')) return;
    directory.value = false;
    nextTick(() => desk.value?.focus());
  }
}

async function openSession(id: string) {
  if (rechecking.value || !props.visible || lib.busy) return;
  search.value?.close();
  if (mobile.value) expanded.value = false;
  if (currentSessionId.value === id) return navigate(false);
  if (!await history.open(id)) return;
  directory.value = false;
  mode.value = window.matchMedia('(max-width:980px)').matches || !lib.current ? 'read' : 'pair';
}

async function jump(id: string) {
  search.value?.close();
  if (mobile.value) expanded.value = false;
  if (directory.value) await navigate(false);
  desk.value?.jump(id);
}

function stop() {
  generation++;
  chat.stopReceiving();
}

// After an ambiguous end only a saved turn can confirm the result. Never auto-resend.
async function send(retry = false) {
  if (!canAsk.value || isThinking.value) return;
  const text = draft.value.trim();
  if (!retry && !text) return;
  const version = ++generation;
  if (retry) {
    if (chat.canRecover.value && await chat.recoverLast()) return;
    if (version !== generation || !canAsk.value) return;
    await chat.retryLast();
  } else {
    draft.value = '';
    await chat.sendMessage(text);
  }
  const answer = lastAnswer.value;
  if (answer?.status === 'stopped') return;
  for (const delay of [0, 500, 1500]) {
    if (!chat.canRecover.value || version !== generation) return;
    if (delay) await new Promise(resolve => window.setTimeout(resolve, delay));
    if (version !== generation || !props.visible || answer !== lastAnswer.value ||
        !chat.canRecover.value || await chat.recoverLast()) return;
  }
}

watch(() => lib.blocked, blocked => {
  if (!blocked) return;
  directory.value = true;
  history.hide();
  if (props.visible) void history.refresh();
});
watch(() => props.visible, visible => {
  if (!visible) {
    history.hide();
    profile.value = false;
    search.value?.close();
    rail.value?.closest('#workspace')?.querySelectorAll('dialog[open]').forEach(d => (d as HTMLDialogElement).close());
  } else {
    void history.refresh();
    if (lib.current || directory.value) void verifyScope();
  }
}, {flush:'sync'});
let poll: number;
onMounted(() => {
  if (props.visible) void history.refresh();
  media.addEventListener('change', resize);
  poll = window.setInterval(() => {
    if (!props.visible || document.hidden || opening.value) return;
    if (lib.current && !lib.blocked && !lib.busy) void lib.refresh(true);
    if (!listing.value) void history.refresh();
  }, 30000);
});
onBeforeUnmount(() => {
  disposed.value = true;
  history.hide();
  history.clearEvidence();
  generation++;
  window.clearInterval(poll);
  media.removeEventListener('change', resize);
  lib.dispose();
  chat.dispose();
});
</script>

<template>
  <div class="account-workspace" @keydown.esc="drawer && fold()">
    <div v-if="drawer" class="shade" @click="fold" />
    <aside ref="rail" v-show="expanded" class="rail" aria-label="主导航" :class="{drawer}" :inert="rechecking">
      <div class="identity">
        <TideMark class="brand" /><b>DeepBlue <span>Brain</span></b>
        <button title="收起侧栏" aria-label="收起侧栏" @click="fold"><PanelLeftClose /></button>
      </div>
      <div class="new">
        <button class="primary" @click="navigate(false,true)"><Plus />新建对话</button>
        <button title="搜索当前问答和资料" aria-label="搜索当前问答和资料" @click="term = ''; search?.showModal()"><Search /></button>
      </div>
      <nav>
        <button :aria-current="directory ? 'page' : undefined" @click="navigate(true)"><LibraryBig />知识库管理</button>
        <button :aria-current="!directory ? 'page' : undefined" @click="navigate(false)"><MessagesSquare />智能问答</button>
        <template v-if="!maskScope && (sessions.length || next || listError)">
          <h3>最近对话</h3>
          <button v-for="row in sessions" :key="row.session_id" class="session" :title="row.title ?? '未命名对话'"
            :aria-current="!directory && currentSessionId === row.session_id ? 'true' : undefined"
            :disabled="isThinking || lib.busy" :aria-busy="opening === row.session_id" @click="openSession(row.session_id)"><span>{{row.title || '未命名对话'}}</span></button>
          <button v-if="listError" @click="history.refresh()">重试加载会话</button>
          <button v-else-if="next" :disabled="listing" @click="history.refresh(true)">更多对话</button>
        </template>
      </nav>
      <footer>
        <button class="user" title="我的账号" aria-label="我的账号" aria-haspopup="dialog" @click="profile=true">
          <strong>{{ username[0].toUpperCase() }}</strong><bdi class="account" :title="username">{{ username }}</bdi><ChevronRight />
        </button>
        <button id="logout" title="退出登录" aria-label="退出登录" @click="emit('logout')"><LogOut /></button>
      </footer>
    </aside>
    <main :inert="drawer">
      <header class="bar">
        <button v-if="!expanded" ref="openRail" title="展开侧栏" aria-label="展开侧栏" @click="fold"><PanelLeftOpen /></button>
        <b>{{ directory ? '知识库管理' : '智能问答' }}</b>
        <div v-if="!directory" class="modes" role="group" aria-label="问答布局">
          <button v-for="item in modes" :key="item.id" :aria-pressed="mode === item.id" @click="mode = item.id">
            <component :is="item.icon" />{{item.label}}
          </button>
        </div>
        <button id="palette" title="工作区外观" aria-label="工作区外观" @click="emit('palette')"><Palette /></button>
      </header>
      <div v-if="historyError" class="history-error" role="alert">{{historyError}}<button aria-label="关闭" @click="historyError = ''"><X /></button></div>
      <div class="surface" :class="{masked: maskScope || opening}" :inert="rechecking || !!opening" :aria-busy="rechecking || !!opening">
        <LibraryDirectory v-if="directory" :lib="lib" :illustrated="illustrated" @ask="navigate(false)" />
        <ReadingDesk v-else ref="desk" v-model="draft" :lib="lib" :look="look" :illustrated="illustrated"
          v-model:policy="policy" :owner-id="ownerId" :read-only="readOnly"
          :messages="messages" :mode="mode" :busy="isThinking" :enabled="canAsk"
          @evidence="history.evidence" @invalid="invalid" @revoked="lib.revoke()" @fresh="navigate(false,true)"
          @send="send()" @stop="stop" @retry="send(true)" @directory="navigate(true)" @mode="mode = $event" />
      </div>
      <p v-if="maskScope" role="status">正在核对资料范围…</p>
      <p v-else-if="opening" role="status">正在打开会话…</p>
    </main>
    <AccountProfile v-if="profile && visible" :username="username" :account-id="ownerId" @close="profile=false" />
    <dialog ref="search" aria-label="搜索当前问答和资料">
      <div><Search /><input autofocus v-model="term" aria-label="搜索" placeholder="搜索当前问答和资料" />
        <button aria-label="关闭" @click="search?.close()"><X /></button></div>
      <section>
        <button v-for="q in questions.filter(q => q.content.includes(term))" :key="q.id" @click="jump(q.id)">{{ q.content }}</button>
        <button v-for="doc in lib.documents.filter(d => d.filename.includes(term))" :key="doc.document_id"
          @click="search?.close(); navigate(true)"><LibraryBig />{{doc.filename}}</button>
        <p>当前问答与资料中没有匹配项</p>
      </section>
    </dialog>
  </div>
</template>

<style scoped src="./styles/folio.css"></style>
