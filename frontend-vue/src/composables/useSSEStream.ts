import { ref, type Ref } from 'vue';
import { RagStatus, type SSEEvent, type LogEntry } from '@/types';
import { SSE_EVENT_TO_STAGE, SSE_EVENT_TO_TYPE } from '@/constants';

function createStreamState() {
  const currentStatus: Ref<RagStatus> = ref(RagStatus.IDLE);
  return { isStreaming: ref(false), currentStatus, idleTimer: undefined as number | undefined };
}

// 单机的 App、文档和问答仍共用进度。每个私聊工作区独立持有状态和计时器。
const local = createStreamState();

/**
 * SSE 流处理 Composable
 */
export function useSSEStream({ isolated = false } = {}) {
  const state = isolated ? createStreamState() : local;
  const { currentStatus, isStreaming } = state;
  /**
   * 将 SSE 事件转换为日志条目
   */
  const eventToLog = (event: SSEEvent): LogEntry => {
    const stage = SSE_EVENT_TO_STAGE[event.type] || 'SYS';
    const type = SSE_EVENT_TO_TYPE[event.type] || 'info';

    let message = '';
    let details = '';

    switch (event.type) {
      // 后端实际事件类型
      case 'connected':
        message = `Connected to session: ${event.data.session_id || ''}`;
        break;
      case 'retrieval_status':
        message = `Retrieval status: ${event.data.status || ''}`;
        break;
      case 'answer_chunk':
        message = event.data.content || '';
        break;
      case 'citations':
        message = `Citations added: ${event.data.citations?.length || 0} sources`;
        break;
      case 'done':
        message = 'Response completed';
        break;
      case 'file_skipped':
        message = `Skipped file: ${event.data.filename || ''}`;
        details = event.data.reason || '';
        break;

      // 查询解析与增强
      case 'resolved':
        message = `Query resolved: ${event.data.resolved || event.data.original || ''}`;
        break;
      case 'query_rewritten':
        message = `Query augmented: "${event.data.original || ''}" → "${event.data.rewritten || ''}"`;
        break;

      // 多查询扩展
      case 'multi_query_start':
        message = `Expanding into multiple queries: "${event.data.original || ''}"`;
        break;
      case 'multi_query_done':
        message = `Expanded to ${event.data.count || 0} query variants`;
        details = event.data.variants?.join(' | ') || '';
        break;

      // 混合检索
      case 'hybrid_search_start':
        // RRF 融合只用排名，没有权重可显示
        message = `Hybrid search: vector + BM25, fused by ${(event.data.fusion || 'rrf').toUpperCase()} (k=${event.data.rrf_k ?? 60})`;
        break;
      case 'bm25_indexing':
        message = `Building BM25 index (${event.data.doc_count || 0} docs)...`;
        break;
      case 'bm25_indexed':
        message = `BM25 index ready (${event.data.doc_count || 0} docs)`;
        break;

      // 通用事件类型
      case 'query_received':
        message = `Query: ${event.data.question || ''}`;
        break;
      case 'embedding_start':
        message = 'Embedding query...';
        break;
      case 'embedding_done':
        message = `Embedding completed (${event.data.chunk_count || 0} chunks)`;
        break;
      case 'retrieval_start':
        message = `Searching knowledge base (top ${event.data.top_k || 5})...`;
        break;
      case 'retrieval_done':
        message = `Found ${event.data.num_documents || event.data.result_count || 0} candidates`;
        details = event.data.distances ? `Distances: ${JSON.stringify(event.data.distances)}` : '';
        break;
      case 'retrieval_results':
        const results = event.data.results || [];
        message = `Retrieved ${results.length} results (total: ${event.data.total ?? results.length})`;
        if (results.length > 0) {
          const top = results[0];
          // 直接用后端 relevance，不在展示层重算或换算
          const relevance = typeof top.relevance === 'number' ? top.relevance : 0;
          const basis = top.relevance_basis === 'rerank' ? 'rerank' : 'cosine';
          const via = Array.isArray(top.retrieved_by) && top.retrieved_by.length
            ? `, via: ${top.retrieved_by.join('+')}`
            : '';
          details = `Top match: ${top.file} (relevance: ${relevance.toFixed(3)} [${basis}]${via})`;
        }
        break;
      case 'rerank_start':
        message = 'Re-ranking results...';
        break;
      case 'rerank_done':
        message = `重排完成：${event.data.candidates ?? "未知"} 个候选，最终返回 ${event.data.top_k ?? "未知"} 条`;
        break;
      case 'generation_start':
        message = `Generating response (${event.data.num_docs || 0} docs)...`;
        break;
      case 'generation_chunk':
        message = event.data.chunk || '';
        break;
      case 'generation_done':
        message = 'Generation completed';
        break;
      case 'answer_complete':
        message = 'Answer delivered';
        details = `Session: ${event.data.session_id || 'N/A'}`;
        break;

      // 上传阶段事件
      case 'upload_start':
        message = `Starting upload: ${event.data.total_files || event.data.file_count || 0} file(s)`;
        break;
      case 'file_received':
        message = `File received: ${event.data.filename || ''}`;
        details = `Size: ${event.data.size || 0} bytes`;
        break;
      case 'parsing_start':
        message = `Parsing: ${event.data.filename || ''}`;
        break;
      case 'parsing_done':
        message = `Parsed ${event.data.chars || 0} characters`;
        break;
      case 'chunking_start':
        message = 'Chunking text...';
        break;
      case 'chunking_done':
        message = `Created ${event.data.chunk_count || 0} chunks`;
        break;
      case 'embedding_progress':
        message = `Embedding progress: ${event.data.current || 0}/${event.data.total || 0} (${event.data.percentage || 0}%)`;
        break;
      case 'storing_start':
        message = 'Storing vectors...';
        break;
      case 'storing_done':
        message = `Stored ${event.data.chunk_count || 0} vectors`;
        break;
      case 'indexing_done':
        message = `Indexing completed (${event.data.chunk_count ?? 0} chunks)`;
        break;
      case 'upload_complete':
        message = `Upload complete: ${event.data.filename || ''}`;
        details = `Total chunks: ${event.data.chunk_count || 0}`;
        break;
      case 'all_complete':
        message = `All uploads complete (${event.data.total || event.data.total_files || 0} files, ${event.data.success || 0} succeeded)`;
        break;

      case 'error':
        message = `Error: ${event.data.message || event.data.error || 'Unknown error'}`;
        details = event.data.detail || '';
        break;

      default:
        message = `[${event.type}]`;
    }

    return {
      id: `log-${Date.now()}-${Math.random()}`,
      timestamp: Date.now(),
      type,
      stage,
      message,
      details
    };
  };

  const cancelIdle = () => {
    if (state.idleTimer !== undefined) {
      window.clearTimeout(state.idleTimer);
      state.idleTimer = undefined;
    }
  };

  const resetStatus = () => {
    cancelIdle();
    currentStatus.value = RagStatus.IDLE;
    isStreaming.value = false;
  };

  const updateStatusFromEvent = (eventType: string) => {
    cancelIdle();

    if (eventType === 'query_received') {
      currentStatus.value = RagStatus.WAITING;
    } else if (eventType.includes('embedding')) {
      currentStatus.value = RagStatus.EMBEDDING;
    } else if (eventType.includes('retrieval') || eventType.includes('search')) {
      currentStatus.value = RagStatus.SEARCHING;
    } else if (eventType.includes('generation') || eventType.includes('generating') || eventType === 'answer_chunk') {
      currentStatus.value = RagStatus.GENERATING;
    } else if (eventType.includes('upload')) {
      currentStatus.value = RagStatus.UPLOADING;
    } else if (eventType === 'done' || eventType === 'answer_complete' || eventType === 'all_complete' || eventType === 'error') {
      currentStatus.value = RagStatus.COMPLETE;
      state.idleTimer = window.setTimeout(resetStatus, 2000);
    }
  };

  return {
    isStreaming,
    currentStatus,
    resetStatus,
    eventToLog,
    updateStatusFromEvent
  };
}
