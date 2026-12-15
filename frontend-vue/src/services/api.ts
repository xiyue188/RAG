import { API_BASE_URL } from '@/constants';
import type {
  AnswerSource, BackendChunkInfo, BackendDocumentListResponse, SourcePolicy, SSEEvent, ThresholdConfig,
} from '@/types';
import { readSSE } from './sse.ts';

type Replacement = { document_id: string; expected_version: string };
export type ChatHistoryTurn = { question: string; content: string; traceId: string };
export type ChatScope = { kb_id: string; document_ids?: string[] };
type ScopedHistory = {
  turns: ChatHistoryTurn[];
  scope: ChatScope | undefined;
  versions: Record<string, string> | null;
  memberId: string | null;
};

function workspaceHeaders(ownerId: string) {
  if (!ownerId.trim() || ownerId.trim() !== ownerId) throw new Error('缺少工作区身份');
  return { 'X-Workspace-User': ownerId };
}

export class ChatRequestError extends Error {
  readonly code: string;
  readonly invalidDoneSource: boolean;

  constructor(code: string, invalidDoneSource = false) {
    super('问答请求未能完成');
    this.code = code;
    this.invalidDoneSource = invalidDoneSource;
  }
}

// 只保留可处理的业务码。通用 403（如来源被拒）不能据此判断库或登录失效。
function accessError(code: unknown) {
  switch (code) {
    case 'authentication_required':
    case 'access_revoked': return 'access_revoked';
    case 'identity_unavailable': return code;
    case 'library_access_revoked':
    case 'library_access_unavailable':
    case 'conversation_unavailable': return 'library_access_revoked';
    case 'new_conversation_required':
    case 'unexpected_library_scope': return 'unexpected_library_scope';
  }
}

async function checkChatResponse(response: Response, operation: 'history' | 'run' | 'stream') {
  if (response.ok) return;
  if (response.status === 401) throw new ChatRequestError('access_revoked');
  const body = await response.json().catch(() => null);
  const code = body?.detail ?? body?.code;
  const access = accessError(code);
  // 运行或会话不可见时，库问答需要复核原选区。明确的撤权仍直接处理。
  if (response.status === 404 && operation !== 'stream' &&
      (code === 'conversation_unavailable' || (operation === 'run' && !access))) {
    throw new ChatRequestError('conversation_unavailable');
  }
  throw new ChatRequestError(access ?? 'http_error');
}

export function validRunTrace(id: unknown): id is string {
  return typeof id === 'string' && id !== '.' && id !== '..' && /^[A-Za-z0-9_.-]{1,36}$/.test(id);
}

function validAnswerSource(source: unknown): source is AnswerSource {
  return source === 'documents' || source === 'general' || source === 'disabled' || source === 'insufficient';
}

function validScopeId(id: unknown): id is string {
  return typeof id === 'string' && id.length > 0 && id.length <= 36 && id.trim() === id;
}

// 省略 document_ids 表示全库，不能把拼错的字段或非法数组过滤成省略。
export function validChatScope(scope: ChatScope) {
  if (!scope || !validScopeId(scope.kb_id) || scope.kb_id === 'local' ||
      Object.keys(scope).some(key => key !== 'kb_id' && key !== 'document_ids')) return false;
  const ids = scope.document_ids;
  return ids === undefined || (Array.isArray(ids) && ids.length <= 500 && ids.every(validScopeId) && new Set(ids).size === ids.length);
}

function validVersions(scope: ChatScope, versions: unknown): versions is Record<string, string> {
  if (!versions || typeof versions !== 'object' || Array.isArray(versions)) return false;
  const entries = Object.entries(versions);
  const ids = scope.document_ids;
  return entries.every(([id, version]) => validScopeId(id) && validScopeId(version)) &&
    (ids === undefined || (entries.length === ids.length && ids.every(id => Object.hasOwn(versions, id))));
}

function checkUploadReceipt(data: Record<string, unknown>, filename: string, target?: Replacement) {
  const { document_id, version_id, chunk_count } = data;
  if (data.success !== true || data.filename !== filename ||
      typeof document_id !== 'string' || !document_id.trim() ||
      typeof version_id !== 'string' || !version_id.trim() ||
      typeof chunk_count !== 'number' || !Number.isSafeInteger(chunk_count) || chunk_count <= 0) {
    throw new Error('上传成功回执无效，请核对文档列表');
  }
  if (target && (document_id !== target.document_id || version_id.trim() === target.expected_version.trim())) {
    throw new Error('替换目标不符或版本未更新，请核对文档列表');
  }
}

// API 服务类
class ApiService {
  private baseUrl: string;

  constructor(baseUrl: string = API_BASE_URL) {
    this.baseUrl = baseUrl;
  }

  // ==================== 配置 API ====================

  /**
   * 获取相关性阈值。
   *
   * 阈值只能有一份，在后端 config.py。此前两个组件各自硬编码且值不同
   * （50 与 0.75），而后端实际用第三个值 —— 同一个 relevance 在仪表盘
   * 显示"足以支撑回答"、在引用卡片显示警告色，后端却判定不可答。
   * 不要把返回值再抄成常量。
   */
  async getThresholds(): Promise<ThresholdConfig> {
    const response = await fetch(`${this.baseUrl}/config/thresholds`);
    if (!response.ok) {
      throw new Error(`Failed to fetch thresholds: ${response.statusText}`);
    }
    return response.json();
  }

  // ==================== 文档管理 API ====================

  /**
   * 获取所有文档列表
   * @param includeChunks 是否包含切片详情（默认 false）
   */
  async getDocuments(includeChunks: boolean = false): Promise<BackendDocumentListResponse> {
    const url = includeChunks
      ? `${this.baseUrl}/documents?include_chunks=true`
      : `${this.baseUrl}/documents`;

    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(`Failed to fetch documents: ${response.statusText}`);
    }
    return response.json();
  }

  private versionedUrl(fileName: string, expectedVersion: string, suffix = ''): string {
    if (!expectedVersion?.trim()) throw new Error('缺少文档版本，请刷新后重试');
    const query = new URLSearchParams({ expected_version: expectedVersion });
    return `${this.baseUrl}/documents/${encodeURIComponent(fileName)}${suffix}?${query}`;
  }

  private async checkDocumentResponse(response: Response): Promise<void> {
    if (response.ok) return;
    const body = await response.json().catch(() => null);
    const detail = response.status < 500 && typeof body?.detail === 'string'
      ? body.detail : response.statusText;
    throw new Error(`HTTP ${response.status} ${detail}`);
  }

  async getDocumentChunks(fileName: string, expectedVersion: string): Promise<BackendChunkInfo[]> {
    const response = await fetch(this.versionedUrl(fileName, expectedVersion, '/chunks'));
    await this.checkDocumentResponse(response);
    return response.json();
  }

  async deleteDocument(fileName: string, expectedVersion: string): Promise<void> {
    const response = await fetch(this.versionedUrl(fileName, expectedVersion), { method: 'DELETE' });
    await this.checkDocumentResponse(response);
  }

  // 替换条件作用于整个请求，每次只发送一份文件。
  async uploadDocumentsStream(
    file: File,
    onEvent: (event: SSEEvent) => void,
    replacement?: Replacement
  ): Promise<void> {
    let url = `${this.baseUrl}/documents/upload/stream`;
    const target = replacement && { ...replacement };
    if (target) {
      if (!target.document_id?.trim() || !target.expected_version?.trim()) {
        throw new Error('缺少替换目标或版本，请刷新后重试');
      }
      url += `?${new URLSearchParams(target)}`;
    }
    const formData = new FormData();
    formData.append('files', file);
    const response = await fetch(url, { method: 'POST', body: formData });
    await this.checkDocumentResponse(response);

    let fileSuccess: boolean | undefined;
    let summary: SSEEvent | undefined;
    for await (const event of readSSE(response)) {
      const { type, data } = event;
      if (summary || type === 'done') throw new Error('上传终态重复或顺序错误');
      if (type === 'all_complete') {
        if (fileSuccess === undefined || data.total !== 1 ||
            data.success !== Number(fileSuccess) || data.failed !== Number(!fileSuccess)) {
          throw new Error('上传汇总与文件结果不一致，请核对文档列表');
        }
        summary = event;
        continue;
      }
      // 文件失败也有批次汇总，由 Vue 展示逐文件失败原因。
      if (type === 'upload_complete' || type === 'error' || type === 'file_skipped') {
        if (fileSuccess !== undefined) throw new Error('上传回执重复');
        if (type === 'upload_complete') {
          checkUploadReceipt(data, file.name, target);
        } else if (data.filename !== undefined && data.filename !== file.name) {
          throw new Error('上传回执文件名不符');
        }
        fileSuccess = type === 'upload_complete';
      }
      await onEvent(event);
    }
    if (!summary) throw new Error('未收到完整上传汇总，请核对文档列表');
    await onEvent(summary);
  }

  // ==================== 聊天 API ====================

  async isChatRunSaved(traceId: string, sessionId: string, ownerId: string, signal?: AbortSignal): Promise<boolean> {
    signal?.throwIfAborted();
    if (!validRunTrace(traceId)) return false;
    const response = await fetch(`${this.baseUrl}/runs/${encodeURIComponent(traceId)}`, {
      method: 'GET', mode: 'same-origin', cache: 'no-store', headers: workspaceHeaders(ownerId), signal,
    });
    await checkChatResponse(response, 'run');
    const run = await response.json();
    signal?.throwIfAborted();
    return response.status === 200 && run?.trace_id === traceId && run.status === 'ok' &&
      run.stage === 'complete' && run.session_id === sessionId;
  }

  async getChatHistory(sessionId: string, ownerId: string, signal?: AbortSignal): Promise<ChatHistoryTurn[]> {
    const { turns } = await this.readHistory(sessionId, ownerId, signal);
    return turns;
  }

  async getScopedHistory(sessionId: string, ownerId: string, signal: AbortSignal): Promise<ScopedHistory> {
    const { turns, body } = await this.readHistory(sessionId, ownerId, signal, true);
    const { scope, scope_versions: versions, scope_member_id: memberId } = body;
    if (scope === null && versions === null && memberId === null) {
      return { turns, scope: undefined, versions, memberId };
    }
    if (!validChatScope(scope) || !validVersions(scope, versions) || (memberId !== null && !validScopeId(memberId))) {
      throw new Error('会话资料范围无效');
    }
    return { turns, scope, versions, memberId };
  }

  private async readHistory(sessionId: string, ownerId: string, signal?: AbortSignal, includeScope = false) {
    signal?.throwIfAborted();
    if (!sessionId.trim() || sessionId === '.' || sessionId === '..') throw new Error('会话 ID 无效');
    const query = includeScope ? '?include_scope=true' : '';
    const response = await fetch(`${this.baseUrl}/chat/history/${encodeURIComponent(sessionId)}${query}`, {
      method: 'GET', mode: 'same-origin', cache: 'no-store', headers: workspaceHeaders(ownerId), signal,
    });
    await checkChatResponse(response, 'history');
    const body = await response.json();
    signal?.throwIfAborted();
    const rows = body?.history;
    if (body?.session_id !== sessionId || !Array.isArray(rows) || rows.length % 2 !== 0) {
      throw new Error('会话历史不完整');
    }
    const turns: ChatHistoryTurn[] = [];
    for (let i = 0; i < rows.length; i += 2) {
      const user = rows[i], answer = rows[i + 1];
      const traceId = answer?.metadata?.trace_id;
      if (user?.role !== 'user' || typeof user.content !== 'string' ||
          answer?.role !== 'assistant' || typeof answer.content !== 'string' || !answer.content.trim() ||
          typeof traceId !== 'string' || !traceId.trim() || traceId !== traceId.trim()) {
        throw new Error('会话轮次无效');
      }
      turns.push({ question: user.content, content: answer.content, traceId });
    }
    return { turns, body };
  }

  /**
   * 发送聊天消息（SSE 流式版本）
   * @param question 用户问题
   * @param sessionId 私聊首轮不传会话 ID
   * @param useRetrieval 是否使用知识库检索（RAG开关）
   * @param onEvent SSE 事件回调
   * @param signal 停止接收，不代表服务端已撤销本轮
   * @param ownerId 私聊工作区预期账号，由服务端与登录身份核对
   * @param onPendingTrace 暂存待核对的追踪号和来源，正常结束前不交付 done
   * @param scope 账号库问答范围。省略是个人问答，空数组仍绑定知识库。
   * @param policy 仅库问答的严格策略需要显式发送。
   */
  async sendChatStream(
    question: string,
    sessionId: string | undefined,
    useRetrieval: boolean,
    onEvent: (event: SSEEvent) => void,
    signal?: AbortSignal,
    ownerId?: string,
    onPendingTrace?: (traceId: string, source: AnswerSource) => void,
    scope?: ChatScope,
    policy?: SourcePolicy,
  ): Promise<void> {
    signal?.throwIfAborted();
    const account = ownerId !== undefined;
    const scoped = scope !== undefined;
    if ((account && useRetrieval !== scoped) || (scoped && (!account || !validChatScope(scope)))) {
      throw new ChatRequestError('unexpected_library_scope');
    }
    const emptySelection = scope?.document_ids?.length === 0;
    const requestBody = {
      question,
      session_id: sessionId,
      use_retrieval: useRetrieval,
      enable_citation: !account || scoped,
      kb_id: scope?.kb_id,
      document_ids: scope?.document_ids,
      source_policy: scoped && policy === 'strict' ? policy : undefined,
    };

    const response = await fetch(`${this.baseUrl}/chat/stream`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(account && workspaceHeaders(ownerId)),
      },
      mode: 'same-origin',
      body: JSON.stringify(requestBody),
      signal
    });

    await checkChatResponse(response, 'stream');

    // 正文实时交付；成功回执等到排除后续重复终态和残帧后再交付。
    let receipt: SSEEvent | undefined;
    let connectedId: string | undefined;
    let acceptedTrace: string | undefined;
    for await (const event of readSSE(response, signal)) {
      signal?.throwIfAborted();
      const { type, data } = event;
      if (account && type === 'error') {
        const code = accessError(data.code);
        if (code) throw new ChatRequestError(code);
      }
      if (account && type === 'connected') {
        if ((data.trace_id !== undefined && !validRunTrace(data.trace_id)) ||
            (connectedId !== undefined && data.trace_id !== acceptedTrace)) {
          throw new ChatRequestError('invalid_stream');
        }
        connectedId = data.session_id;
        acceptedTrace = data.trace_id;
      }
      if (acceptedTrace && (type === 'done' || type === 'error') && data.trace_id !== acceptedTrace) {
        throw new ChatRequestError('invalid_stream');
      }
      if (receipt || type === 'all_complete' || type === 'upload_complete') {
        if (account) throw new ChatRequestError('invalid_stream');
        throw new Error('回答终态重复或顺序错误');
      }
      if (type === 'error') {
        await onEvent(event);
        throw new Error(data.message || data.error || '回答失败');
      }
      if (emptySelection && ((type === 'retrieval_results' && (data.results?.length || data.total > 0)) ||
          (type === 'generation_start' && data.num_docs > 0) || (type === 'citations' && data.citations?.length))) {
        throw new ChatRequestError('unexpected_library_scope');
      }
      if (type === 'done') {
        const { success, trace_id, source } = data;
        if (success !== true || !validRunTrace(trace_id)) {
          if (account) throw new ChatRequestError('invalid_stream');
          throw new Error('回答完成回执无效');
        }
        if (account) {
          if (data.session_id !== undefined && data.session_id !== connectedId) {
            throw new ChatRequestError(scoped ? 'session_mismatch' : 'invalid_stream');
          }
          if (!connectedId || trace_id.trim() !== trace_id) {
            throw new ChatRequestError('invalid_stream');
          }
          if (!validAnswerSource(source)) throw new ChatRequestError('invalid_stream', true);
          if (scoped && (source === 'disabled' || (emptySelection && source === 'documents'))) {
            throw new ChatRequestError('unexpected_library_scope');
          }
          if (!scoped && source !== 'disabled') throw new ChatRequestError('invalid_stream');
          onPendingTrace?.(trace_id, source);
        } else if (!validAnswerSource(source)) {
          throw new Error('回答完成回执无效');
        }
        receipt = { type, data: { success, trace_id, source } };
        continue;
      }
      if ((type === 'answer_chunk' || type === 'generation_chunk') &&
          typeof (data.content ?? data.chunk) !== 'string') {
        throw new Error('回答片段格式错误');
      }
      await onEvent(event);
    }
    signal?.throwIfAborted();
    if (!receipt) throw new Error('未收到回答完成回执，请核对会话历史');
    await onEvent(receipt);
  }
}

// 导出单例
export const apiService = new ApiService();
