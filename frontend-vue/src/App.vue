<template>
  <div class="flex flex-col h-dvh w-screen overflow-hidden font-sans bg-deep-950 text-slate-200">
    <nav aria-label="工作区" class="grid grid-cols-3 shrink-0 bg-deep-900 border-b border-deep-800 xl:hidden">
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
      <div class="w-full xl:block xl:w-1/4" :class="{ hidden: panel !== '知识库' }">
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
          :messages="messages"
          :is-rag-enabled="isRagEnabled"
          :is-thinking="isThinking"
          :chunk-map="chunkMap"
          :active="panel === '问答'"
          @toggle-rag="toggleRag"
          @send-message="sendMessage"
          @stop-receiving="stopReceiving"
          @retry-last="retryLast"
          @clear-chat="clearChat"
          @citation-hover="handleCitationHover"
        />
      </div>

      <!-- Brain -->
      <div class="w-full xl:block xl:w-1/3 xl:max-w-[560px]" :class="{ hidden: panel !== '运行日志' }">
        <BrainPanel
          :logs="logs"
          :current-relevance="currentRelevance"
          :relevance-basis="relevanceBasis"
          :answer="lastAnswer"
          :rag-status="currentStatus"
        />
      </div>
    </div>

    <!-- ICP 备案号 -->
    <div class="flex-shrink-0 w-full text-center py-1.5 bg-deep-950 border-t border-slate-800">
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
import { ref, computed } from 'vue';
import { Layers, MessagesSquare, Terminal } from 'lucide-vue-next';
import LibraryPanel from './components/LibraryPanel.vue';
import ChatPanel from './components/ChatPanel.vue';
import BrainPanel from './components/BrainPanel.vue';
import { useDocuments } from './composables/useDocuments';
import { useChat } from './composables/useChat';
import { useSSEStream } from './composables/useSSEStream';
import type { LogEntry } from './types';

const panels = [
  { name: '知识库', icon: Layers }, { name: '问答', icon: MessagesSquare }, { name: '运行日志', icon: Terminal },
];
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
} = useDocuments(logs);

// 聊天功能（传入 chunk 高亮回调）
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
  clearChat
} = useChat(logs, setHighlightedChunks);

// SSE 流状态
const { currentStatus } = useSSEStream();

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
