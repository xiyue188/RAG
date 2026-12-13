<template>
  <div class="flex flex-col overflow-hidden font-sans bg-deep-950 text-slate-200" :class="ownerId ? 'h-full min-h-0 flex-1' : 'h-dvh w-screen'">
    <nav aria-label="工作区" class="grid shrink-0 bg-deep-900 border-b border-deep-800 xl:hidden" :class="ownerId ? 'grid-cols-2' : 'grid-cols-3'">
      <button
        v-for="tab in panels" :key="tab.name" :aria-pressed="panel === tab.name"
        @click="panel = tab.name"
        class="flex items-center justify-center gap-1 h-12 text-sm border-b-2"
        :class="panel === tab.name ? 'text-neon-blue border-neon-blue' : 'text-slate-400 border-transparent'"
      >
        <component :is="tab.icon" :size="16" />{{ tab.name }}
      </button>
    </nav>
    <!-- Main panels row -->
    <div class="flex flex-1 overflow-hidden">
      <!-- Library -->
      <div v-if="!ownerId" class="w-full xl:block xl:w-1/4" :class="{ hidden: panel !== '知识库' }">
        <LibraryPanel
          :files="files"
          :highlighted-chunk-ids="highlightedChunkIds"
          :is-uploading="isUploading"
          :upload-progress="uploadProgress"
          @toggle-file="toggleFile"
          @expand-file="loadDocumentChunks"
          @upload="handleUpload"
          @delete-file="handleDeleteFile"
        />
      </div>

      <!-- Chat -->
      <div class="flex-1 min-w-0 xl:block" :class="{ hidden: panel !== '问答' }">
        <ChatPanel
          :private-chat="!!ownerId"
          :messages="messages"
          :is-rag-enabled="isRagEnabled"
          :is-thinking="isThinking"
          :chunk-map="chunkMap"
          :active="panel === '问答'"
          @toggle-rag="toggleRag"
          @send-message="submitQuestion"
          @stop-receiving="stopQuestion"
          @retry-last="repeatQuestion"
          @clear-chat="clearChat"
          @citation-hover="handleCitationHover"
        />
      </div>

      <!-- Brain -->
      <div class="w-full xl:block xl:w-1/3 xl:max-w-[560px]" :class="{ hidden: panel !== '运行日志' }">
        <BrainPanel
          :private-chat="!!ownerId"
          :logs="logs"
          :current-relevance="currentRelevance"
          :relevance-basis="relevanceBasis"
          :answer="lastAnswer"
          :rag-status="currentStatus"
        />
      </div>
    </div>

    <!-- ICP 备案号 -->
    <div v-if="!ownerId" class="flex-shrink-0 w-full text-center py-1.5 bg-deep-950 border-t border-slate-800">
      <a
        href="http://beian.miit.gov.cn/"
        target="_blank"
        rel="noopener noreferrer"
        class="text-xs text-slate-500 hover:text-slate-300 transition-colors"
      >沪ICP备2026007801号-1</a>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onBeforeUnmount } from 'vue';
import { Layers, MessagesSquare, Terminal } from 'lucide-vue-next';
import LibraryPanel from './components/LibraryPanel.vue';
import ChatPanel from './components/ChatPanel.vue';
import BrainPanel from './components/BrainPanel.vue';
import { useDocuments } from './composables/useDocuments';
import { useChat } from './composables/useChat';
import type { LogEntry } from './types';

const { ownerId } = defineProps<{ ownerId?: string }>();
const emit = defineEmits<{ invalid: []; unavailable: [] }>();
const panels = [
  { name: '知识库', icon: Layers }, { name: '问答', icon: MessagesSquare }, { name: '运行日志', icon: Terminal },
].slice(ownerId ? 1 : 0);
const panel = ref('问答');

// 全局日志状态
const logs = ref<LogEntry[]>([]);

// 文档管理
const {
  files,
  isUploading,
  uploadProgress,
  highlightedChunkIds,
  toggleFile,
  uploadDocuments,
  deleteDocument,
  loadDocumentChunks,
  setHighlightedChunks
} = useDocuments(logs, !ownerId);

// 停止核对也要取消调用方等待中的重试和后续定时读回。
let checkVersion = 0;
function stopQuestion() {
  checkVersion++;
  stopReceiving();
}

const {
  messages,
  isThinking,
  isRagEnabled,
  currentRelevance,
  relevanceBasis,
  lastAnswer,
  sendMessage,
  toggleRag,
  stopReceiving,
  retryLast,
  canRecover,
  recoverLast,
  clearChat,
  currentStatus,
  dispose,
} = useChat(logs, ownerId ? undefined : setHighlightedChunks, ownerId ? {
  ownerId, onInvalid: () => emit('invalid'), onUnavailable: () => {
    checkVersion++;
    emit('unavailable');
  },
} : undefined);
onBeforeUnmount(dispose);

// After an ambiguous end only the saved turn can confirm the result. Never resend here.
async function checkInterrupted() {
  const original = lastAnswer.value;
  const version = checkVersion;
  if (original?.status === 'stopped') return;
  // A disconnect can precede the server commit. Never attach a delayed read to a newer turn.
  for (const delay of [0, 500, 1500]) {
    if (!canRecover.value) return;
    if (delay) await new Promise(resolve => window.setTimeout(resolve, delay));
    if (version !== checkVersion || original !== lastAnswer.value || !canRecover.value || await recoverLast()) return;
  }
}

async function submitQuestion(text: string) {
  await sendMessage(text);
  await checkInterrupted();
}

async function repeatQuestion() {
  const original = lastAnswer.value;
  const version = ++checkVersion;
  if (canRecover.value && await recoverLast()) return;
  if (version !== checkVersion || original !== lastAnswer.value) return;
  await retryLast();
  await checkInterrupted();
}

// 构建 chunkId → { content, sourceName } 映射，供 ChatPanel 显示悬浮卡片
const chunkMap = computed(() => {
  const map: Record<string, { content: string; sourceName: string }> = {};
  for (const file of files.value) {
    for (const chunk of file.chunks) {
      map[chunk.id] = { content: chunk.content, sourceName: file.name };
    }
  }
  return map;
});

// 事件处理
const handleUpload = (selectedFiles: File[]) => {
  uploadDocuments(selectedFiles);
};

const handleCitationHover = (chunkId: string | null) => {
  setHighlightedChunks(chunkId ? [chunkId] : lastAnswer.value?.citations ?? []);
};

const handleDeleteFile = (fileName: string) => {
  deleteDocument(fileName);
};
</script>
