import { API_BASE_URL } from '@/constants';
import type {
  BackendChunkInfo, BackendDocumentListResponse, SSEEvent, ThresholdConfig,
} from '@/types';
import { readSSE } from './sse.ts';

type Replacement = { document_id: string; expected_version: string };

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

  /**
   * 发送聊天消息（SSE 流式版本）
   * @param question 用户问题
   * @param sessionId 会话 ID
   * @param useRetrieval 是否使用知识库检索（RAG开关）
   * @param onEvent SSE 事件回调
   * @param signal 停止接收，不代表服务端已撤销本轮
   */
  async sendChatStream(
    question: string,
    sessionId: string,
    useRetrieval: boolean,
    onEvent: (event: SSEEvent) => void,
    signal?: AbortSignal
  ): Promise<void> {
    signal?.throwIfAborted();
    const requestBody = {
      question,
      session_id: sessionId,
      use_retrieval: useRetrieval,
      enable_citation: true  // 保持启用引用显示
    };

    const response = await fetch(`${this.baseUrl}/chat/stream`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify(requestBody),
      signal
    });

    if (!response.ok) {
      throw new Error(`Chat failed: ${response.statusText}`);
    }

    // 正文实时交付；成功回执等到排除后续重复终态和残帧后再交付。
    let receipt: SSEEvent | undefined;
    for await (const event of readSSE(response, signal)) {
      signal?.throwIfAborted();
      const { type, data } = event;
      if (receipt || type === 'all_complete' || type === 'upload_complete') {
        throw new Error('回答终态重复或顺序错误');
      }
      if (type === 'error') {
        await onEvent(event);
        throw new Error(data.message || data.error || '回答失败');
      }
      if (type === 'done') {
        const { success, trace_id, source } = data;
        if (success !== true || typeof trace_id !== 'string' || !trace_id.trim() ||
            (source !== 'documents' && source !== 'general' && source !== 'disabled')) {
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
