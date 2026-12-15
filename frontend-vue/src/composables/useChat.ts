import { computed, reactive, ref, shallowRef, type Ref } from 'vue';
import {
  apiService, ChatRequestError, validChatScope, validRunTrace, type ChatHistoryTurn, type ChatScope,
} from '@/services/api';
import { ANSWER_STATUS } from '@/constants';
import type { AnswerSource, AnswerStatus, CitationDetail, LogEntry, Message, SourcePolicy, SSEEvent } from '@/types';
import { useSSEStream } from './useSSEStream';

const newSession = () => `session-${crypto.getRandomValues(new Uint32Array(4)).join('-')}`;
type StreamCitation = Omit<CitationDetail, 'chunkId'> & { chunk_id: string };
type Receipt = { source: AnswerSource; traceId: string; citations: CitationDetail[] };
type Recovery = { sessionId: string; question: string; answer: Message; acceptedTrace?: string; receipt?: Receipt };

function validSessionId(id: unknown): id is string {
  return typeof id === 'string' && !!id.trim() && id.trim() === id && id !== '.' && id !== '..';
}

function snapshotScope(selected: ChatScope | undefined) {
  const scope = selected && { ...selected };
  if (Array.isArray(scope?.document_ids)) scope.document_ids = [...scope.document_ids];
  return scope;
}

function sameScope(saved: ChatScope | undefined, selected: ChatScope | undefined) {
  if (!saved || !selected) return saved === selected;
  const ids = saved.document_ids;
  return saved.kb_id === selected.kb_id && ids?.length === selected.document_ids?.length &&
    (!Array.isArray(ids) || ids.every((id, i) => id === selected.document_ids?.[i]));
}

// 账号日志不记录消解、改写或扩展后的私人问题。
const libraryEvents = new Set([
  'retrieval_status', 'hybrid_search_start', 'bm25_indexing', 'bm25_indexed',
  'rerank_start', 'rerank_done', 'retrieval_results', 'retrieval_done', 'citations',
]);

export type PrivateChatOptions = {
  ownerId: string;
  onInvalid: () => void;
  onUnavailable: () => void;
  getScope?: () => ChatScope | undefined;
  getPolicy?: () => SourcePolicy;
  recheckScope?: () => Promise<boolean>;
  onRevoked?: () => void;
};

export function useChat(
  logs: Ref<LogEntry[]>, onCitationsReceived?: (chunkIds: string[]) => void, workspace?: PrivateChatOptions,
) {
  const ownerId = workspace?.ownerId;
  const messages: Ref<Message[]> = ref([]);
  const active = shallowRef<{ controller: AbortController; answer: Message; recheckingScope?: boolean } | null>(null);
  const isThinking = computed(() => !!active.value);
  const localRag = ref(true);
  const isRagEnabled = workspace ? computed(() => workspace.getScope?.() !== undefined) : localRag;
  const currentRelevance = ref(0);
  const lastAnswer = computed(() => messages.value.at(-1));
  const recovery = shallowRef<Recovery>();
  const canRecover = computed(() => !!recovery.value && !active.value);
  const unresolvedQuestions = new Set<string>();
  const acceptedTraces = new Set<string>();
  const relevanceBasis = computed(() => lastAnswer.value?.relevanceBasis ?? null);
  const { eventToLog, updateStatusFromEvent, currentStatus, resetStatus } = useSSEStream({ isolated: !!workspace });
  const currentSessionId = ref<string>();
  let chatScope: ChatScope | undefined;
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

  const confirm = (answer: Message, receipt: Receipt) => {
    answer.source = receipt.source;
    answer.traceId = receipt.traceId;
    if (receipt.source === 'documents') {
      answer.citationDetails = receipt.citations;
      answer.citations = [...new Set(receipt.citations.map(c => c.chunkId))];
    }
    finish(answer, 'complete');
  };

  const reset = () => {
    const pending = active.value;
    active.value = null;
    pending?.controller.abort();
    recovery.value = undefined;
    unresolvedQuestions.clear();
    acceptedTraces.clear();
    currentSessionId.value = undefined;
    chatScope = undefined;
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

  const restoreHistory = (id: string, turns: ChatHistoryTurn[], scope: ChatScope | undefined): boolean => {
    if (disposed || !workspace || !ownerId?.trim() || active.value) return false;
    const selected = workspace.getScope?.();
    if (messages.value.length && !sameScope(chatScope, selected)) reset();
    if (!validSessionId(id) || !Array.isArray(turns) || !turns.length) return false;
    if ((scope !== undefined && !validChatScope(scope)) || (selected !== undefined && !validChatScope(selected)) ||
        !sameScope(scope, selected)) return false;

    const traces = new Set<string>();
    const restored: Message[] = [];
    for (const item of turns) {
      if (!item || typeof item.question !== 'string' || !item.question.trim() ||
          typeof item.content !== 'string' || !item.content.trim() ||
          !validRunTrace(item.traceId) || traces.has(item.traceId)) return false;
      traces.add(item.traceId);
      const messageId = `msg-${turn + traces.size}`;
      const timestamp = Date.now();
      // 历史只提供原文与追踪号。来源、策略和引用由对应运行的回放补齐。
      restored.push({ id: messageId, role: 'user', content: item.question, timestamp }, {
        id: `${messageId}-ai`, role: 'ai', content: item.content, timestamp, status: 'complete',
        traceId: item.traceId, ragEnabled: scope !== undefined,
      });
    }
    reset();
    turn += turns.length;
    chatScope = snapshotScope(scope);
    for (const trace of traces) acceptedTraces.add(trace);
    currentSessionId.value = id;
    messages.value = restored;
    return true;
  };

  // 父组件切换范围时会清空对话。另核对当前值以覆盖原地修改和清空前已到达的帧。
  const isCurrent = (controller: AbortController) => {
    if (active.value?.controller !== controller) return false;
    if (sameScope(chatScope, workspace?.getScope?.())) return true;
    reset();
    return false;
  };

  const handleAccess = (code: unknown) => {
    if (!workspace) return;
    if (code === 'access_revoked') {
      dispose();
      workspace.onInvalid();
    } else if (code === 'identity_unavailable') {
      workspace.onUnavailable();
    } else if (chatScope !== undefined && (code === 'library_access_revoked' || code === 'unexpected_library_scope')) {
      reset();
      workspace.onRevoked?.();
    }
  };

  // 新协议先确认受理的运行已保存。旧协议仍可直接核对历史。
  const recoverLast = async (): Promise<boolean> => {
    const target = recovery.value;
    if (!target || !ownerId || active.value || target.answer !== lastAnswer.value) return false;
    const controller = new AbortController();
    const { answer, receipt, acceptedTrace } = target;
    active.value = { controller, answer };
    if (!isCurrent(controller)) return false;
    try {
      if (acceptedTrace) {
        const runSaved = await apiService.isChatRunSaved(acceptedTrace, target.sessionId, ownerId, controller.signal);
        if (!isCurrent(controller) || !runSaved) return false;
      }
      const history = await apiService.getChatHistory(target.sessionId, ownerId, controller.signal);
      if (!isCurrent(controller)) return false;
      const saved = history.at(-1);
      if (!saved || (acceptedTrace ? saved.traceId !== acceptedTrace : acceptedTraces.has(saved.traceId)) ||
          saved.question !== target.question || !saved.content.startsWith(answer.content) ||
          (receipt && (saved.traceId !== receipt.traceId || saved.content !== answer.content))) return false;
      let confirmed = 0;
      for (const [i, message] of messages.value.entries()) {
        if (message.status !== 'complete') continue;
        const previous = history[confirmed++];
        if (!previous || message.traceId === saved.traceId || message.traceId !== previous.traceId ||
            message.content !== previous.content || messages.value[i - 1]?.content !== previous.question) return false;
      }
      if (history.length !== confirmed + 1) return false;

      currentSessionId.value = target.sessionId;
      recovery.value = undefined;
      answer.content = saved.content;
      delete answer.failureHint;
      // 运行状态和历史不提供来源。仅保留旧版个人问答的默认值。
      if (receipt) confirm(answer, receipt);
      else {
        answer.traceId = saved.traceId;
        if (!acceptedTrace && !chatScope) answer.source = 'disabled';
        finish(answer, 'complete');
      }
      return true;
    } catch (error) {
      if (!isCurrent(controller) || !(error instanceof ChatRequestError)) return false;
      if (chatScope && error.code === 'conversation_unavailable') {
        // 父组件遮蔽内容并复核授权与版本。通过后仍需下一次读历史确认本轮。
        active.value.recheckingScope = true;
        let verified = false;
        try {
          verified = (await workspace?.recheckScope?.()) === true;
        } catch {
          // 无法复核时按库失效处理。
        }
        if (isCurrent(controller) && !verified) handleAccess('library_access_revoked');
      } else {
        handleAccess(error.code);
      }
      return false;
    } finally {
      if (active.value?.controller === controller) active.value = null;
    }
  };

  const sendMessage = async (text: string, requestedRetrieval?: boolean, requestedPolicy?: SourcePolicy) => {
    if (disposed || !text.trim() || active.value || (workspace && !ownerId?.trim())) return;
    const selected = workspace?.getScope?.();
    if (messages.value.length && !sameScope(chatScope, selected)) return reset();
    const useRetrieval = requestedRetrieval ?? (workspace ? selected !== undefined : localRag.value);
    if (workspace && useRetrieval !== (selected !== undefined)) return;
    const scope = snapshotScope(selected);
    chatScope = scope;
    if (!workspace) currentSessionId.value ??= newSession();
    const sessionId = currentSessionId.value;
    // 旧协议下此前中断的同题也可能已经提交，不能仅凭历史中多出一轮认领。
    if (workspace && sessionId && (recovery.value || lastAnswer.value?.status === 'unconfirmed')) {
      const previous = messages.value.at(-2);
      if (previous?.role === 'user') unresolvedQuestions.add(previous.content);
    }
    const needsTrace = unresolvedQuestions.has(text);
    const policy = scope ? requestedPolicy ?? workspace?.getPolicy?.() ?? 'smart' : 'smart';
    const id = `msg-${++turn}`;
    const answer = reactive<Message>({
      id: `${id}-ai`, role: 'ai', content: '', timestamp: Date.now(),
      status: 'streaming', ragEnabled: useRetrieval, policy,
    });
    messages.value.push({ id, role: 'user', content: text, timestamp: Date.now() }, answer);
    const controller = new AbortController();
    active.value = { controller, answer };
    // 已见过受理编号的对话须等本轮 connected，首帧丢失时不借用上一轮的会话。
    recovery.value = workspace && sessionId && !acceptedTraces.size && !needsTrace
      ? { sessionId, question: text, answer } : undefined;
    updateStatusFromEvent('query_received');
    currentRelevance.value = 0;
    onCitationsReceived?.([]);

    // 正文实时显示；引用、来源与追踪 ID 仅在整条流成功后一起生效。
    let receipt: Receipt | undefined;
    let citations: CitationDetail[] = [];
    let failed = false;
    let failureCode: string | undefined;
    let invalidDoneSource = false;
    let connectedId: string | undefined;
    let acceptedTrace: string | undefined;
    const traceConflict = (id: string) => acceptedTrace ? id !== acceptedTrace :
      acceptedTraces.has(id) || messages.value.some(m => m.traceId === id);
    const logStart = logs.value.length;
    const rejectSession = () => {
      failed = true;
      answer.content = '';
      recovery.value = undefined;
      if (scope) {
        logs.value.splice(logStart);
        currentRelevance.value = 0;
        delete answer.relevanceBasis;
      }
    };
    const onEvent = ({ type, data }: SSEEvent) => {
      if (!isCurrent(controller) || failed) return;
      if (type === 'error') {
        failed = true;
        failureCode = data.code;
        if (data.code !== 'persistence' && data.code !== 'chat_unconfirmed') recovery.value = undefined;
        if (data.code === 'persistence') answer.failureHint = '未确认保存，请核对会话历史';
        if (data.code === 'busy') answer.failureHint = '当前会话仍在处理，请稍后再试';
        if (scope && data.code === 'history') answer.failureHint = '会话历史读取失败，请稍后再试';
        if (scope && data.code === 'retrieval') answer.failureHint = '检索未完成，请核对知识库状态';
        if (scope && data.code === 'generation') answer.failureHint = '回答生成中断，内容不完整';
        return;
      }
      if (workspace && type === 'connected') {
        const id = data.session_id;
        if (!validSessionId(id) || (sessionId && sessionId !== id) || (connectedId && connectedId !== id)) {
          return rejectSession();
        }
        if (data.trace_id && traceConflict(data.trace_id)) return rejectSession();
        connectedId = id;
        acceptedTrace = data.trace_id;
        if (acceptedTrace) acceptedTraces.add(acceptedTrace);
        if (acceptedTrace || !needsTrace) recovery.value = { sessionId: id, question: text, answer, acceptedTrace };
        return;
      }
      if (type === 'done') {
        const { success, trace_id, source } = data;
        if (workspace && (!connectedId || traceConflict(trace_id))) return;
        if (success === true && typeof trace_id === 'string' && trace_id.trim() &&
            (source === 'documents' || source === 'general' || source === 'disabled' || source === 'insufficient')) {
          receipt = { source, traceId: trace_id, citations };
          recovery.value = undefined;
        }
        return;
      }
      if (workspace && type !== 'answer_chunk' && type !== 'generation_chunk' && type !== 'generation_start' &&
          !(scope && scope.document_ids?.length !== 0 && libraryEvents.has(type))) return;
      if (workspace && !connectedId) return rejectSession();
      if (type === 'answer_complete') return;
      updateStatusFromEvent(type);
      if (type === 'answer_chunk' || type === 'generation_chunk') {
        answer.content += data.content ?? data.chunk ?? '';
        return;
      }
      if (!scope || type !== 'citations') logs.value.push({ ...eventToLog({ type, data }), chat: true });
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

    const onPendingTrace = (traceId: string, source: AnswerSource) => {
      if (!isCurrent(controller) || !connectedId || failed) return;
      recovery.value = answer.content.trim() && !traceConflict(traceId)
        ? { sessionId: connectedId, question: text, answer, acceptedTrace, receipt: { traceId, source, citations } } : undefined;
    };
    try {
      await apiService.sendChatStream(
        text, sessionId, useRetrieval, onEvent, controller.signal, ownerId, onPendingTrace, scope, policy,
      );
    } catch (error) {
      if (!isCurrent(controller)) return;
      if (workspace && error instanceof ChatRequestError) {
        invalidDoneSource = error.invalidDoneSource && !!acceptedTrace &&
          recovery.value?.acceptedTrace === acceptedTrace;
        if (error.code === 'session_mismatch' || (acceptedTrace && error.code === 'invalid_stream' && !invalidDoneSource)) rejectSession();
        failed = error.code !== 'invalid_stream';
        failureCode = error.code;
        if (invalidDoneSource) {
          answer.failureHint = '完成回执来源无效，已保留追踪号，可核对会话历史';
        } else {
          recovery.value = undefined;
        }
      }
      // 断流或协议错误不能推断是否已提交。
      receipt = undefined;
    }
    if (!isCurrent(controller)) return;
    if (failed || !receipt || !answer.content.trim()) {
      const uncertain = workspace && (failureCode === 'chat_unconfirmed' || failureCode === 'persistence' || invalidDoneSource);
      finish(answer, failed && !uncertain ? 'failed' : 'unconfirmed');
      handleAccess(failureCode);
      return;
    }
    if (workspace) currentSessionId.value = connectedId;
    confirm(answer, receipt);
  };

  const stopReceiving = () => {
    if (!active.value) return;
    if (active.value.recheckingScope) return reset();
    const { controller, answer } = active.value;
    if (answer.status === 'streaming') finish(answer, 'stopped');
    else active.value = null;
    controller.abort();
  };

  const retryLast = () => {
    // 工作区在核对未通过后也会调用此入口。受理过的待核对请求只能继续只读查询。
    if (recovery.value?.acceptedTrace) return;
    const question = messages.value.at(-2);
    const answer = lastAnswer.value;
    if (question?.role === 'user' && answer && answer.status !== 'complete') {
      return sendMessage(question.content, answer.ragEnabled, answer.policy);
    }
  };

  const toggleRag = () => {
    if (!workspace && !disposed) localRag.value = !localRag.value;
  };

  return {
    messages, currentSessionId, restoreHistory, isThinking, isRagEnabled, currentRelevance, relevanceBasis, lastAnswer,
    currentStatus, sendMessage, toggleRag, stopReceiving, clearChat, retryLast, canRecover, recoverLast, dispose,
  };
}
