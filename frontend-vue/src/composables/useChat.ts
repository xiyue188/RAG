import { computed, reactive, ref, shallowRef, type Ref } from 'vue';
import { apiService } from '@/services/api';
import { ANSWER_STATUS } from '@/constants';
import { RagStatus, type AnswerSource, type AnswerStatus, type CitationDetail, type LogEntry, type Message, type SSEEvent } from '@/types';
import { useSSEStream } from './useSSEStream';

const newSession = () => `session-${crypto.getRandomValues(new Uint32Array(4)).join('-')}`;
type StreamCitation = Omit<CitationDetail, 'chunkId'> & { chunk_id: string };

export function useChat(logs: Ref<LogEntry[]>, onCitationsReceived?: (chunkIds: string[]) => void) {
  const messages: Ref<Message[]> = ref([]);
  const active = shallowRef<{ controller: AbortController; answer: Message } | null>(null);
  const isThinking = computed(() => !!active.value);
  const isRagEnabled = ref(true);
  const currentRelevance = ref(0);
  const lastAnswer = computed(() => messages.value.at(-1));
  const relevanceBasis = computed(() => lastAnswer.value?.relevanceBasis ?? null);
  const { eventToLog, updateStatusFromEvent, currentStatus } = useSSEStream();
  let sessionId = newSession();
  let turn = 0;

  const finish = (answer: Message, status: Exclude<AnswerStatus, 'streaming'>) => {
    answer.status = status;
    active.value = null;
    onCitationsReceived?.(answer.citations ?? []);
    if (status === 'complete') updateStatusFromEvent('done');
    else currentStatus.value = RagStatus.IDLE;
    logs.value.push({
      id: `log-${answer.id}`, timestamp: Date.now(), stage: 'SYS', chat: true,
      type: status === 'complete' ? 'success' : status === 'failed' ? 'error' : 'warning',
      message: ANSWER_STATUS[status], details: answer.failureHint ?? answer.traceId,
    });
  };

  const sendMessage = async (text: string, useRetrieval = isRagEnabled.value) => {
    if (!text.trim() || active.value) return;
    const id = `msg-${++turn}`;
    const answer = reactive<Message>({
      id: `${id}-ai`, role: 'ai', content: '', timestamp: Date.now(),
      status: 'streaming', ragEnabled: useRetrieval,
    });
    messages.value.push({ id, role: 'user', content: text, timestamp: Date.now() }, answer);
    const controller = new AbortController();
    active.value = { controller, answer };
    updateStatusFromEvent('query_received');
    currentRelevance.value = 0;
    onCitationsReceived?.([]);

    // 正文实时显示；引用、来源与追踪 ID 仅在整条流成功后一起生效。
    let receipt: { source: AnswerSource; traceId: string } | undefined;
    let citations: CitationDetail[] = [];
    let failed = false;
    const onEvent = ({ type, data }: SSEEvent) => {
      if (active.value?.controller !== controller || failed) return;
      if (type === 'error') {
        failed = true;
        if (data.code === 'persistence') answer.failureHint = '未确认保存，请核对会话历史';
        if (data.code === 'busy') answer.failureHint = '当前会话仍在处理，请稍后再试';
        return;
      }
      if (type === 'done') {
        const { success, trace_id, source } = data;
        if (success === true && typeof trace_id === 'string' && trace_id.trim() &&
            (source === 'documents' || source === 'general' || source === 'disabled')) {
          receipt = { source, traceId: trace_id };
        }
        return;
      }
      if (type === 'answer_complete') return;
      updateStatusFromEvent(type);
      if (type === 'answer_chunk' || type === 'generation_chunk') {
        answer.content += data.content ?? data.chunk ?? '';
        return;
      }
      logs.value.push({ ...eventToLog({ type, data }), chat: true });
      if (type === 'retrieval_results') {
        const top = data.results?.[0];
        if (typeof top?.relevance === 'number') currentRelevance.value = Math.max(0, Math.min(1, top.relevance));
        if (top?.relevance_basis === 'rerank' || top?.relevance_basis === 'cosine') {
          answer.relevanceBasis = top.relevance_basis;
        }
      } else if (type === 'citations' || type === 'citation_generated') {
        const items: StreamCitation[] = Array.isArray(data.citations) ? data.citations : [data.citations];
        citations = items.filter(c => c?.chunk_id).map((c, i) => ({
          number: c.number ?? i + 1, chunkId: c.chunk_id,
          file: c.file || 'unknown', category: c.category || '', content: c.content || '',
          relevance: typeof c.relevance === 'number' ? c.relevance : undefined,
        }));
      }
    };

    try {
      await apiService.sendChatStream(text, sessionId, useRetrieval, onEvent, controller.signal);
    } catch {
      // 只有 error 事件能确认服务端失败。断流或协议错误不能推断是否已提交。
      receipt = undefined;
    }
    if (active.value?.controller !== controller) return;
    if (failed || !receipt || !answer.content.trim()) {
      finish(answer, failed ? 'failed' : 'unconfirmed');
      return;
    }
    answer.source = receipt.source;
    answer.traceId = receipt.traceId;
    if (receipt.source === 'documents') {
      answer.citationDetails = citations;
      answer.citations = [...new Set(citations.map(c => c.chunkId))];
    }
    finish(answer, 'complete');
  };

  const stopReceiving = () => {
    if (!active.value) return;
    const { controller, answer } = active.value;
    finish(answer, 'stopped');
    controller.abort();
  };

  const clearChat = () => {
    stopReceiving();
    sessionId = newSession();
    messages.value = [];
    logs.value = logs.value.filter(log => !log.chat);
    currentRelevance.value = 0;
    currentStatus.value = RagStatus.IDLE;
    onCitationsReceived?.([]);
  };

  const retryLast = () => {
    const question = messages.value.at(-2);
    const answer = lastAnswer.value;
    if (question?.role === 'user' && answer && answer.status !== 'complete') {
      return sendMessage(question.content, answer.ragEnabled);
    }
  };

  const toggleRag = () => { isRagEnabled.value = !isRagEnabled.value; };

  return {
    messages, isThinking, isRagEnabled, currentRelevance, relevanceBasis, lastAnswer,
    sendMessage, toggleRag, stopReceiving, clearChat, retryLast,
  };
}
