// 文档分块
export interface Chunk {
  id: string;
  content: string;
  sourceId: string;
  score?: number;
}

// 知识库文件
export interface KnowledgeFile {
  id: string;
  versionId?: string; // 本地示例没有发布版本
  name: string;
  type: 'pdf' | 'txt' | 'md' | 'docx';
  size: string;
  isEnabled: boolean;
  chunks: Chunk[];
  chunkCount: number;
  chunksLoaded: boolean;
  description: string;
  uploadTime?: string;
}

export type AnswerSource = 'documents' | 'general' | 'disabled' | 'insufficient';
export type AnswerStatus = 'streaming' | 'complete' | 'failed' | 'unconfirmed' | 'stopped';
export type SourcePolicy = 'smart' | 'strict';
export type Occurrence = {
  number: number; chunk_id: string; answer_offset: number;
  sentence_idx?: number; start_utf16?: number; end_utf16?: number;
};
export interface Evidence {
  schema_version: 1;
  source?: AnswerSource;
  source_policy?: SourcePolicy;
  candidate: Array<{
    chunk_id: string; file: string | null; relevance: number | null;
    rank: number; retrieved_by: string | null; used_in_answer: boolean;
  }>;
  context: { chunk_ids: string[] };
  cited: { chunk_ids: string[] };
  citation_occurrences: Occurrence[];
  support_verification: { status: 'not_performed' | 'not_recorded'; verified: null; verify_score: null };
  selection_reason: string | null;
  score_basis: string | null;
  top_relevance: number | null;
}

// 聊天消息
export interface Message {
  id: string;
  role: 'user' | 'ai';
  content: string;
  timestamp: number;
  citations?: string[];
  /** 按引用出现顺序的完整引用信息（来自后端 citations 事件） */
  citationDetails?: CitationDetail[];
  status?: AnswerStatus;
  failureHint?: string;
  traceId?: string;
  source?: AnswerSource;
  policy?: SourcePolicy;
  evidence?: Evidence;
  replayStatus?: 'loading' | 'complete' | 'corrupt' | 'not_recorded' | 'error';
  relevanceBasis?: 'rerank' | 'cosine';
  ragEnabled?: boolean;  // 发送时的 RAG 状态快照
}

/** 后端引用的完整信息（对应 _stream_with_citations 发送的每条 citation） */
export interface CitationDetail {
  /**
   * 角标编号，与正文 [n] 对应。
   * 后端按 chunk_id 去重：同一 chunk 被引多次共享同一编号，
   * 因此 citationDetails 里每个编号只出现一条。
   */
  number?: number;
  chunkId: string;
  locator?: {
    document_id: string; version_id: string; chunk_id: string;
    seq: number; char_start: number; char_end: number;
  };
  file: string;
  category: string;
  content: string;
  /**
   * 该证据与查询的相关性，[0,1] 越大越相关，由 rag/scoring.py 统一计算。
   * 注意语义边界：这是"该 chunk 与查询有多相关"，
   * 不是"这句话真的被该 chunk 支持" —— 后者需要 citation_verify（M3）。
   */
  relevance?: number;
}

// 日志条目
export interface LogEntry {
  id: string;
  timestamp: number;
  type: 'info' | 'success' | 'warning' | 'error' | 'process';
  stage: 'USER' | 'EMBED' | 'SEARCH' | 'HIT' | 'GEN' | 'SYS' | 'UPLOAD' | 'PARSE' | 'CHUNK' | 'STORE';
  message: string;
  details?: string;
  chat?: boolean;
}

// RAG 状态枚举
export enum RagStatus {
  IDLE = 'IDLE',
  WAITING = 'WAITING',
  EMBEDDING = 'EMBEDDING',
  SEARCHING = 'SEARCHING',
  GENERATING = 'GENERATING',
  UPLOADING = 'UPLOADING',
  COMPLETE = 'COMPLETE'
}

// SSE 事件类型
export type SSEEventType =
  // 对话阶段事件
  | 'connected' | 'resolved' | 'query_rewritten'
  | 'retrieval_status' | 'multi_query_start' | 'multi_query_done'
  | 'hybrid_search_start' | 'bm25_indexing' | 'bm25_indexed'
  | 'retrieval_results' | 'retrieval_done'
  | 'rerank_start' | 'rerank_done'
  | 'generation_start' | 'answer_chunk' | 'citations' | 'done'
  // 兼容旧事件名称
  | 'query_received' | 'session_start' | 'conversation_context_loaded'
  | 'hybrid_check_start' | 'query_rewrite_start' | 'query_rewrite_done'
  | 'embedding_start' | 'embedding_done' | 'retrieval_start'
  | 'generation_chunk' | 'generation_done' | 'citation_generated' | 'answer_complete'
  // 摄入阶段事件
  | 'upload_start' | 'file_received' | 'parsing_start' | 'parsing_done'
  | 'chunking_start' | 'chunking_done' | 'file_skipped'
  | 'embedding_start_ingestion'
  | 'embedding_progress' | 'embedding_done_ingestion' | 'storing_start'
  | 'storing_done' | 'indexing_done' | 'upload_complete' | 'all_complete'
  | 'error';

// SSE 事件数据结构
export interface SSEEvent {
  type: SSEEventType;
  data: any;
}

// 后端切片信息 (对应 backend/schemas ChunkInfo)
export interface BackendChunkInfo {
  id: string;
  content: string;
  index: number;
}

// 后端文档响应（单个文档，对应 backend/schemas DocumentInfo）
export interface BackendDocument {
  document_id: string;
  version_id: string;
  file: string;
  category: string;
  chunks?: BackendChunkInfo[];  // 可选的切片列表
  chunk_count?: number;
}

// 后端文档列表响应
export interface BackendDocumentListResponse {
  documents: BackendDocument[];
  total: number;
}

/**
 * 相关性阈值，由 GET /config/thresholds 下发。
 *
 * **不要在前端硬编码这两个数。** 它们是领域规则的参数，唯一真相源是
 * 后端 config.py。此前 BrainPanel 与 ChatPanel 各写死一份且值不同，
 * 同一个 relevance 在两个组件里显示不同颜色，而后端用的是第三个值。
 */
export interface ThresholdConfig {
  /** 低于此相关性的片段不进 prompt 上下文 */
  retrieval_min: number;
  /** top1 低于此相关性则判定知识库无答案 */
  answerable_min: number;
}
