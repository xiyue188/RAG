import { ref, onMounted, type Ref } from 'vue';
import { apiService } from '@/services/api';
import type { KnowledgeFile, LogEntry, BackendDocumentListResponse, SSEEvent } from '@/types';
import { useSSEStream } from './useSSEStream';

/**
 * 文档管理 Composable
 */
export function useDocuments(logs: Ref<LogEntry[]>, loadLocal = true) {
  const files: Ref<KnowledgeFile[]> = ref([]);
  const isUploading = ref(false);
  const uploadProgress = ref(0);
  // 🎯 当前高亮的chunk IDs（用于问答时显示引用）
  const highlightedChunkIds: Ref<Set<string>> = ref(new Set());

  const { eventToLog, updateStatusFromEvent } = useSSEStream();
  let listRequest = 0;

  const logDocument = (type: LogEntry['type'], message: string) => {
    logs.value.push({
      id: `log-${Date.now()}-${Math.random()}`, timestamp: Date.now(), type, stage: 'SYS', message
    });
    // 窄屏看不到右侧运行日志。
    if (type === 'error') window.alert(message);
  };

  /**
   * 加载文档列表
   */
  const loadDocuments = async () => {
    const request = ++listRequest;
    try {
      const response: BackendDocumentListResponse = await apiService.getDocuments(false);
      if (request !== listRequest) return;

      const previous = new Map(files.value.map(file => [file.id, file]));
      files.value = response.documents.map((doc, index) => {
        const old = previous.get(doc.document_id);
        if (old && old.versionId === doc.version_id) return old;

        const fileName = doc.file || 'unknown';
        const chunks = Array.isArray(doc.chunks) ? doc.chunks : [];

        return {
          id: doc.document_id,
          versionId: doc.version_id,
          name: fileName,
          type: inferFileType(fileName),
          size: 'N/A', // 后端没有返回大小
          isEnabled: old?.isEnabled ?? true,
          // 映射后端返回的 chunks，添加错误处理
          chunks: chunks.map((chunk, idx) => ({
            id: chunk?.id || `chunk-${index}-${idx}`,
            content: chunk?.content || '',
            sourceId: fileName
          })),
          chunkCount: doc.chunk_count ?? chunks.length,
          chunksLoaded: Array.isArray(doc.chunks),
          description: `Category: ${doc.category || 'unknown'}`,
          uploadTime: new Date().toISOString() // 后端没有返回时间
        };
      });

      // 面板按文档 ID 保留展开状态，换版后不能继续展示旧片段。
      for (const file of files.value) {
        const old = previous.get(file.id);
        if (!old || old.versionId === file.versionId || file.chunksLoaded) continue;
        if (old.chunks.length) void loadDocumentChunks(file.id);
        else file.chunksLoaded = true; // 旧请求不再负责当前行的加载状态
      }
      logDocument('info', `Loaded ${response.total} documents with ${files.value.reduce((sum, f) => sum + f.chunkCount, 0)} chunks`);
    } catch (error) {
      if (request !== listRequest) return;
      logDocument('error', `文档列表刷新失败，当前状态未核实，请刷新后重试：${error}`);
    }
  };

  const loadDocumentChunks = async (fileId: string) => {
    const file = files.value.find(item => item.id === fileId);
    if (!file || file.chunks.length) return;

    file.chunksLoaded = false;
    try {
      if (!file.versionId) throw new Error('缺少当前版本，请刷新后重试');
      const chunks = await apiService.getDocumentChunks(file.name, file.versionId);
      if (!files.value.includes(file)) return;
      file.chunks = chunks.map(chunk => ({
        id: chunk.id,
        content: chunk.content || '',
        sourceId: file.name
      }));
      file.chunkCount = chunks.length;
      file.chunksLoaded = true;
    } catch (error) {
      if (!files.value.includes(file)) return;
      // 面板用此标记结束加载；不缓存失败，重新展开才请求新版本。
      file.chunksLoaded = true;
      await loadDocuments();
      logDocument('error', `预览失败「${file.name}」：${error instanceof Error ? error.message : error}。请重新展开文档。`);
    }
  };

  /**
   * 切换文件启用状态
   */
  const toggleFile = (id: string) => {
    const file = files.value.find(f => f.id === id);
    if (file) {
      file.isEnabled = !file.isEnabled;
      logs.value.push({
        id: `log-${Date.now()}`,
        timestamp: Date.now(),
        type: 'info',
        stage: 'SYS',
        message: `File ${file.name} ${file.isEnabled ? 'enabled' : 'disabled'}`
      });
    }
  };

  const uploadOne = async (file: File, existing?: KnowledgeFile) => {
    if (existing && (!existing.id || !existing.versionId)) {
      throw new Error('缺少替换目标或版本，请刷新后重试');
    }
    const replacement = existing?.versionId
      ? { document_id: existing.id, expected_version: existing.versionId }
      : undefined;
    let failure = '';
    let uploaded: SSEEvent | undefined;
    let complete = false;
    await apiService.uploadDocumentsStream(file, event => {
      updateStatusFromEvent(event.type);
      const { type, data } = event;
      // 单文件请求也会发批次汇总。等两个终态一致后才记录成功。
      if (type === 'error' || type === 'file_skipped') {
        failure = data.message || data.error || data.reason || '文档处理失败';
      } else if (type === 'upload_complete') {
        if (data.success === true && data.filename === file.name) uploaded = event;
      } else if (type === 'all_complete') {
        complete = data.total === 1 && data.success === 1 && data.failed === 0;
        if (!complete && !failure) failure = '服务端未成功发布文档';
      } else {
        logs.value.push(eventToLog(event));
        if (type === 'embedding_progress') uploadProgress.value = data.percentage;
      }
    }, replacement);
    if (failure) throw new Error(failure);
    if (!complete || !uploaded) throw new Error('未收到完整上传结果，请核对文档列表');
    logs.value.push(eventToLog(uploaded));
  };

  const uploadDocuments = async (selectedFiles: File[]) => {
    if (!selectedFiles.length || isUploading.value) return;
    isUploading.value = true;
    try {
      for (const file of selectedFiles) {
        uploadProgress.value = 0;
        const existing = files.value.find(item => item.name === file.name);
        if (existing && !window.confirm(`已存在同名文档「${file.name}」，确定用所选文件替换当前版本吗？`)) {
          logDocument('warning', `已取消替换：${file.name}`);
          continue;
        }
        let failure = '';
        try {
          await uploadOne(file, existing);
        } catch (error) {
          updateStatusFromEvent('error');
          failure = `${existing ? '替换' : '上传'}失败「${file.name}」：${error instanceof Error ? error.message : error}`;
        }
        // 即使断流，服务端也可能已发布；下一份同名文件须重新确认。
        await loadDocuments();
        if (failure) logDocument('error', failure);
      }
    } finally {
      isUploading.value = false;
      uploadProgress.value = 0;
    }
  };

  /**
   * 删除文档
   * @param fileName 文档文件名（如 "policies/pet_policy.md"）
   */
  const deleteDocument = async (fileName: string) => {
    try {
      const file = files.value.find(item => item.name === fileName);
      if (!file?.versionId) throw new Error('缺少当前版本，请刷新后重试');
      await apiService.deleteDocument(fileName, file.versionId);
      logDocument('success', `Document deleted: ${fileName}`);
    } catch (error) {
      logDocument('error', `删除失败「${fileName}」：${error instanceof Error ? error.message : error}`);
    }
    await loadDocuments();
  };

  // 推断文件类型
  const inferFileType = (filename: string): 'pdf' | 'txt' | 'md' | 'docx' => {
    const ext = filename.split('.').pop()?.toLowerCase();
    if (ext === 'pdf') return 'pdf';
    if (ext === 'md') return 'md';
    if (ext === 'docx') return 'docx';
    return 'txt';
  };

  // 格式化文件大小
  const formatFileSize = (bytes: number): string => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  /**
   * 设置高亮的chunks（根据引用信息）
   * @param chunkIds 要高亮的chunk IDs
   */
  const setHighlightedChunks = (chunkIds: string[]) => {
    highlightedChunkIds.value = new Set(chunkIds);
    console.log('[Chunk高亮]', chunkIds);
  };

  /**
   * 清除高亮
   */
  const clearHighlights = () => {
    highlightedChunkIds.value = new Set();
  };

  // 组件挂载时加载文档
  if (loadLocal) onMounted(loadDocuments);

  return {
    files,
    isUploading,
    uploadProgress,
    highlightedChunkIds,
    toggleFile,
    uploadDocuments,
    deleteDocument,
    loadDocuments,
    loadDocumentChunks,
    setHighlightedChunks,
    clearHighlights
  };
}
