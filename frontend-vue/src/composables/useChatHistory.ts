import { ref, watch } from 'vue';
import { apiService, ChatRequestError } from '../services/api';
import { listSessions, readReplay, ReplayError, type SessionLink } from '../services/chatReplay';
import type { Message } from '../types';
import type { useChat } from './useChat';
import type { Libraries } from './useLibraries';

export function useChatHistory(ownerId: string, chat: ReturnType<typeof useChat>, lib: Libraries,
                               invalid: () => void, clearDesk: () => void) {
  const sessions = ref<SessionLink[]>([]);
  const next = ref<string | null>(null);
  const listing = ref(false);
  const listError = ref(false);
  const opening = ref('');
  const error = ref('');
  const readOnly = ref(false);
  let listingRequest: AbortController | undefined;
  let openingRequest: AbortController | undefined;
  let evidenceRequest = new AbortController();
  const { currentSessionId, messages } = chat;

  function cancelOpen() {
    openingRequest?.abort();
    openingRequest = undefined;
    opening.value = '';
    error.value = '';
  }

  function clearEvidence() {
    evidenceRequest.abort();
    evidenceRequest = new AbortController();
    readOnly.value = false;
  }

  function hide() {
    cancelOpen();
    listingRequest?.abort();
    sessions.value = [];
    next.value = null;
  }

  async function refresh(more = false) {
    if (more && (!next.value || listing.value)) return;
    listingRequest?.abort();
    const controller = listingRequest = new AbortController();
    listing.value = true;
    listError.value = false;
    try {
      const page = await listSessions(ownerId, controller.signal, more ? next.value! : undefined);
      if (controller.signal.aborted) return;
      const merged = new Map((more ? sessions.value : []).map(row => [row.session_id,row]));
      for (const row of page.sessions) merged.set(row.session_id,row);
      sessions.value = [...merged.values()];
      next.value = page.next_cursor;
    } catch (err) {
      if (controller.signal.aborted) return;
      if (err instanceof ReplayError && err.status === 401) return invalid();
      sessions.value = [];
      next.value = null;
      listError.value = true;
    } finally {
      if (listingRequest === controller) listing.value = false;
    }
  }

  function unavailable(id: string) {
    if (id === currentSessionId.value) clearDesk();
    error.value = '会话已不可用';
    sessions.value = [];
    void refresh();
  }

  async function evidence(answer: Message, retry = false) {
    const id = currentSessionId.value;
    const index = messages.value.indexOf(answer);
    if (!id || !answer.traceId || answer.status !== 'complete' || index < 1 ||
        (answer.replayStatus && !(retry && answer.replayStatus === 'error'))) return;
    const {signal} = evidenceRequest;
    const turn = {question:messages.value[index-1].content, content:answer.content, traceId:answer.traceId};
    answer.replayStatus = 'loading';
    try {
      const replay = await readReplay(ownerId,id,turn,signal);
      if (signal.aborted || currentSessionId.value !== id || messages.value[index] !== answer) return;
      if ((replay.source && answer.source && replay.source !== answer.source) ||
          (replay.policy && answer.policy && replay.policy !== answer.policy)) throw new ReplayError();
      Object.assign(answer,replay);
    } catch (err) {
      if (signal.aborted || currentSessionId.value !== id || messages.value[index] !== answer) return;
      if (err instanceof ReplayError && err.status === 401) return invalid();
      if (err instanceof ReplayError && [403,404].includes(err.status)) return unavailable(id);
      answer.replayStatus = 'error';
    }
  }

  async function open(id: string) {
    cancelOpen();
    if (chat.isThinking.value || id === currentSessionId.value) return false;
    const controller = openingRequest = new AbortController();
    const {signal} = controller;
    opening.value = id;
    try {
      const saved = await apiService.getScopedHistory(id, ownerId, signal);
      signal.throwIfAborted();
      if (!saved.turns.length) throw new ReplayError(404);
      let expanded = false;
      if (saved.scope) {
        if (!saved.versions) throw new ReplayError();
        const result = await lib.restore(saved.scope,signal,saved.versions,saved.memberId);
        signal.throwIfAborted();
        if (!result) throw new ReplayError(404);
        expanded = result === 'expanded';
      } else lib.leave();
      clearDesk();
      if (!chat.restoreHistory(id,saved.turns,expanded ? lib.scope : saved.scope)) throw new ReplayError();
      readOnly.value = expanded;
      return true;
    } catch (err) {
      if (signal.aborted) return false;
      if (err instanceof ChatRequestError && err.code === 'access_revoked') invalid();
      else if ((err instanceof ChatRequestError && ['conversation_unavailable','library_access_revoked'].includes(err.code)) ||
               (err instanceof ReplayError && err.status === 404)) {
        unavailable(id);
        if (lib.current) await lib.refresh();
      }
      else error.value = '会话读取失败，请重试';
      return false;
    } finally {
      if (openingRequest === controller) opening.value = '';
    }
  }

  watch(() => chat.lastAnswer.value?.status === 'complete' && chat.lastAnswer.value.traceId, trace => {
    if (!trace) return;
    if (chat.lastAnswer.value?.policy) void refresh();
    void evidence(chat.lastAnswer.value!);
  });
  return {sessions, next, listing, listError, opening, error, readOnly,
    cancelOpen, clearEvidence, hide, refresh, open, evidence};
}
