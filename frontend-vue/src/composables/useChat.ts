import { computed, reactive, ref, shallowRef, type Ref } from 'vue';
import { apiService, ChatRequestError } from '@/services/api';
import { ANSWER_STATUS } from '@/constants';
import type { AnswerSource, AnswerStatus, CitationDetail, LogEntry, Message, SSEEvent } from '@/types';
import { useSSEStream } from './useSSEStream';

const newSession = () => `session-${crypto.getRandomValues(new Uint32Array(4)).join('-')}`;
type StreamCitation = Omit<CitationDetail, 'chunkId'> & { chunk_id: string };
type Recovery = { sessionId: string; question: string; answer: Message; traceId?: string };

export type PrivateChatOptions = {
  ownerId: string;
  onInvalid: () => void;
  onUnavailable: () => void;
};

export function useChat(
  logs: Ref<LogEntry[]>, onCitationsReceived?: (chunkIds: string[]) => void, workspace?: PrivateChatOptions,
) {
  const ownerId = workspace?.ownerId;
  const messages: Ref<Message[]> = ref([]);
  const active = shallowRef<{ controller: AbortController; answer: Message } | null>(null);
  const isThinking = computed(() => !!active.value);
  const isRagEnabled = ref(!workspace);
  const currentRelevance = ref(0);
  const lastAnswer = computed(() => messages.value.at(-1));
  const recovery = shallowRef<Recovery>();
  const canRecover = computed(() => !!recovery.value && !active.value);
  const unresolvedQuestions = new Set<string>();
  const relevanceBasis = computed(() => lastAnswer.value?.relevanceBasis ?? null);
  const { eventToLog, updateStatusFromEvent, currentStatus, resetStatus } = useSSEStream({ isolated: !!workspace });
  let sessionId = workspace ? undefined : newSession();
  let disposed = false;
  let turn = 0;

  const finish = (answer: Message, status: Exclude<AnswerStatus, 'streaming'>) => {
    answer.status = status;
    active.value = null;
    if (status === 'complete') updateStatusFromEvent('done');
    else resetStatus();
    logs.value.push({
      id: `log-${answer.id}-${status}`, timestamp: Date.now(), stage: 'SYS', chat: true,
      type: status === 'complete' ? 'success' : status === 'failed' ? 'error' : 'warning',
      message: ANSWER_STATUS[status], details: answer.failureHint ?? answer.traceId,
    });
    onCitationsReceived?.(answer.citations ?? []);
  };

  const reset = () => {
    const pending = active.value;
    active.value = null;
    pending?.controller.abort();
    recovery.value = undefined;
    unresolvedQuestions.clear();
    sessionId = workspace || disposed ? undefined : newSession();
    messages.value = [];
    logs.value = workspace || disposed ? [] : logs.value.filter(log => !log.chat);
    currentRelevance.value = 0;
    resetStatus();
    onCitationsReceived?.([]);
  };

  // 只新建本地对话，不删除服务端历史或运行。
  const clearChat = () => {
    if (!disposed) reset();
  };

  const dispose = () => {
    if (disposed) return;
    disposed = true;
    reset();
  };

  const handleIdentity = (code: unknown) => {
    if (!workspace) return;
    if (code === 'access_revoked') {
      dispose();
      workspace.onInvalid();
    } else if (code === 'identity_unavailable') {
      workspace.onUnavailable();
    }
  };

  // 核对只读历史，不重新提问。没有本轮 trace 时，只接受已确认序列之后唯一的新轮次。
  const recoverLast = async (): Promise<boolean> => {
    const target = recovery.value;
    if (!target || !ownerId || active.value || target.answer !== lastAnswer.value) return false;
    const controller = new AbortController();
    const { answer } = target;
    active.value = { controller, answer };
    try {
      const history = await apiService.getChatHistory(target.sessionId, ownerId, controller.signal);
      if (active.value?.controller !== controller) return false;
      const confirmed = messages.value.filter(m => m.status === 'complete');
      const saved = history.at(-1);
      if (!saved || history.length !== confirmed.length + 1 ||
          confirmed.some((m, i) => m.traceId !== history[i].traceId || m.traceId === saved.traceId) ||
          saved.question !== target.question || !saved.content.startsWith(answer.content) ||
          (target.traceId && saved.traceId !== target.traceId)) return false;

      sessionId = target.sessionId;
      recovery.value = undefined;
      answer.content = saved.content;
      answer.traceId = saved.traceId;
      answer.source = 'disabled';
      delete answer.failureHint;
      finish(answer, 'complete');
      return true;
    } catch (error) {
      if (active.value?.controller === controller && error instanceof ChatRequestError) handleIdentity(error.code);
      return false;
    } finally {
      if (active.value?.controller === controller) active.value = null;
    }
  };

  const sendMessage = async (text: string, useRetrieval = isRagEnabled.value) => {
    if (disposed || !text.trim() || active.value || (workspace && (!ownerId?.trim() || useRetrieval))) return;
    // 同会话此前中断的同题也可能已经提交，单靠一个新编号无法区分两次请求。
    if (workspace && sessionId && (recovery.value || lastAnswer.value?.status === 'unconfirmed')) {
      const previous = messages.value.at(-2);
      if (previous?.role === 'user') unresolvedQuestions.add(previous.content);
    }
    const needsTrace = unresolvedQuestions.has(text);
    const id = `msg-${++turn}`;
    const answer = reactive<Message>({
      id: `${id}-ai`, role: 'ai', content: '', timestamp: Date.now(),
      status: 'streaming', ragEnabled: useRetrieval,
    });
    messages.value.push({ id, role: 'user', content: text, timestamp: Date.now() }, answer);
    const controller = new AbortController();
    active.value = { controller, answer };
    recovery.value = workspace && sessionId && !needsTrace
      ? { sessionId, question: text, answer } : undefined;
    updateStatusFromEvent('query_received');
    currentRelevance.value = 0;
    onCitationsReceived?.([]);

    // 正文实时显示；引用、来源与追踪 ID 仅在整条流成功后一起生效。
    let receipt: { source: AnswerSource; traceId: string } | undefined;
    let citations: CitationDetail[] = [];
    let failed = false;
    let failureCode: string | undefined;
    let connectedId: string | undefined;
    const rejectSession = () => {
      failed = true;
      answer.content = '';
      recovery.value = undefined;
    };
    const onEvent = ({ type, data }: SSEEvent) => {
      if (active.value?.controller !== controller || failed) return;
      if (type === 'error') {
        failed = true;
        failureCode = data.code;
        if (data.code !== 'persistence' && data.code !== 'chat_unconfirmed') recovery.value = undefined;
        if (data.code === 'persistence') answer.failureHint = '未确认保存，请核对会话历史';
        if (data.code === 'busy') answer.failureHint = '当前会话仍在处理，请稍后再试';
        return;
      }
      if (workspace && type === 'connected') {
        const id = data.session_id;
        if (typeof id !== 'string' || !id.trim() || id.trim() !== id || id === '.' || id === '..' ||
            (sessionId && sessionId !== id) || (connectedId && connectedId !== id)) {
          return rejectSession();
        }
        connectedId = id;
        if (!needsTrace) recovery.value = { sessionId: id, question: text, answer };
        return;
      }
      if (type === 'done') {
        recovery.value = undefined;
        const { success, trace_id, source } = data;
        if (workspace && (!connectedId || source !== 'disabled' || messages.value.some(m => m.traceId === trace_id))) return;
        if (success === true && typeof trace_id === 'string' && trace_id.trim() &&
            (source === 'documents' || source === 'general' || source === 'disabled')) {
          receipt = { source, traceId: trace_id };
        }
        return;
      }
      if (workspace && type !== 'answer_chunk' && type !== 'generation_chunk' && type !== 'generation_start') return;
      if (workspace && !connectedId) return rejectSession();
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

    const onPendingTrace = (traceId: string) => {
      if (active.value?.controller !== controller || !connectedId || failed) return;
      recovery.value = answer.content.trim() && !messages.value.some(m => m.traceId === traceId)
        ? { sessionId: connectedId, question: text, answer, traceId } : undefined;
    };
    try {
      await apiService.sendChatStream(text, sessionId, useRetrieval, onEvent, controller.signal, ownerId, onPendingTrace);
    } catch (error) {
      if (active.value?.controller !== controller) return;
      if (workspace && error instanceof ChatRequestError) {
        failed = error.code !== 'invalid_stream';
        failureCode = error.code;
        recovery.value = undefined;
      }
      // 断流或协议错误不能推断是否已提交。
      receipt = undefined;
    }
    if (active.value?.controller !== controller) return;
    if (failed || !receipt || !answer.content.trim()) {
      const uncertain = workspace && (failureCode === 'chat_unconfirmed' || failureCode === 'persistence');
      finish(answer, failed && !uncertain ? 'failed' : 'unconfirmed');
      handleIdentity(failureCode);
      return;
    }
    if (workspace) sessionId = connectedId;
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
    if (answer.status === 'streaming') finish(answer, 'stopped');
    else active.value = null;
    controller.abort();
  };

  const retryLast = () => {
    const question = messages.value.at(-2);
    const answer = lastAnswer.value;
    if (question?.role === 'user' && answer && answer.status !== 'complete') {
      return sendMessage(question.content, answer.ragEnabled);
    }
  };

  const toggleRag = () => {
    if (!workspace && !disposed) isRagEnabled.value = !isRagEnabled.value;
  };

  return {
    messages, isThinking, isRagEnabled, currentRelevance, relevanceBasis, lastAnswer,
    currentStatus, sendMessage, toggleRag, stopReceiving, clearChat, retryLast, canRecover, recoverLast, dispose,
  };
}
