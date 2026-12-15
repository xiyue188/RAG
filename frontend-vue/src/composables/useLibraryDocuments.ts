import { reactive } from 'vue';
import { LibraryError, type libraryApi, type Library, type LibraryDocument, type LibraryPreview,
  type LibraryTask, type Upload } from '../services/libraries.ts';

type LocalTask = Omit<LibraryTask, 'status' | 'task_id'> & {
  task_id: null; status: 'sending' | 'unknown' | 'rejected';
};
export type Job = LibraryTask | LocalTask;
type Access = {
  current: () => Library | null; documents: () => LibraryDocument[];
  recheck: () => void; invalidate: () => void; revoke: () => void;
};

// Leave room in the default 30 requests/minute for identity, directory checks and user actions.
const pollIntervalMs = 5000;

export function sizeLabel(bytes: number) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1048576) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / 1048576).toFixed(2)} MiB`;
}

function active(job: Job) {
  return job.status === 'pending' || job.status === 'running';
}

function sameVersion(a?: LibraryDocument, b?: LibraryDocument) {
  return a?.document_id === b?.document_id && a?.version_id === b?.version_id && a?.filename === b?.filename;
}

function matches(job: Job, receipt: LibraryTask) {
  return job.operation_id === receipt.operation_id && (!job.task_id || job.task_id === receipt.task_id) &&
    job.filename === receipt.filename && job.size_bytes === receipt.size_bytes && job.retry_of === receipt.retry_of &&
    job.expected_version === receipt.expected_version && (!job.document_id || job.document_id === receipt.document_id);
}

export function useLibraryDocuments(api: ReturnType<typeof libraryApi>, access: Access) {
  let grant = new AbortController();
  let reading: AbortController | undefined;
  let requested: LibraryDocument | undefined;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let retryAt = 0;
  const state = reactive({
    preview: null as LibraryPreview | null, previewError: '', reading: false,
    tasks: [] as Job[], taskError: '', checking: false, sending: false,
    read, closePreview, reconcile, reset, issue, submit, loadTasks, check,
  });

  function closePreview() {
    reading?.abort();
    reading = requested = undefined;
    state.preview = null;
    state.previewError = '';
    state.reading = false;
  }

  function cancelPoll() {
    clearTimeout(timer);
    timer = undefined;
  }

  function clearTasks() {
    grant.abort();
    cancelPoll();
    retryAt = 0;
    state.tasks = [];
    state.taskError = '';
    state.sending = state.checking = false;
  }

  function reset() {
    clearTasks();
    grant = new AbortController();
    closePreview();
  }

  function reconcile() {
    if (grant.signal.aborted) grant = new AbortController();
    if (requested && !access.documents().some(doc => sameVersion(doc, requested))) closePreview();
  }

  function writerAccessChanged(status: number) {
    if (status === 401) access.invalidate();
    else if (status === 404) access.revoke();
    else if (status === 403) {
      // A writer can remain a reader. Suspend writer requests until the directory is verified.
      clearTasks();
      access.recheck();
    } else return false;
    return true;
  }

  async function read(doc: LibraryDocument) {
    closePreview();
    const kb = access.current();
    if (!kb || !access.documents().some(d => sameVersion(d, doc))) return;
    requested = doc;
    reading = new AbortController();
    const { signal } = reading;
    state.reading = true;
    try {
      const result = await api.preview(kb, doc, signal);
      if (!signal.aborted) state.preview = result;
    } catch (error) {
      if (signal.aborted) return;
      const status = error instanceof LibraryError ? error.status : 0;
      if (status === 401) return access.invalidate();
      if (status === 403) return access.revoke();
      if (status === 404 || status === 409) {
        state.previewError = '该版本已不可用，请核对目录。';
        access.recheck();
      } else state.previewError = '暂时无法读取原文。';
    } finally {
      if (!signal.aborted) state.reading = false;
    }
  }

  function issue({ file, target }: Upload, previous?: LibraryTask): string {
    if (!/\.(pdf|docx|md|txt)$/i.test(file.name)) return '不支持此格式';
    if (!file.size) return '文件为空';
    if (file.size > 10 * 1024 * 1024) return '每份最多 10 MiB';
    if (previous) {
      if (file.name !== previous.filename) return '重试请重新选择同名文件';
      if (previous.status !== 'error' || !state.tasks.some(j => j.task_id === previous.task_id && j.status === 'error') ||
          previous.document_id !== (target?.document_id ?? null) || previous.expected_version !== (target?.version_id ?? null)) {
        return '原任务的目标已变更，请核对目录后重新上传';
      }
    }
    if (!sameVersion(target, access.documents().find(d => d.filename === file.name))) return '目录已变更，请重新选择文件';
    if (state.tasks.some(j => j.filename === file.name && j.status === 'unknown')) return '请先核对上次提交结果';
    if (state.tasks.some(j => j.filename === file.name && (active(j) || j.status === 'sending'))) return '同名文件正在处理';
    return '';
  }

  // GET and POST may see the same operation in either order. A terminal receipt never regresses.
  function merge(receipts: LibraryTask[]) {
    const known = new Map(state.tasks.map(job => [job.operation_id, job]));
    const incoming: LibraryTask[] = [];
    let published = false;
    for (const receipt of receipts) {
      const prior = known.get(receipt.operation_id);
      if (prior && !matches(prior, receipt)) throw new LibraryError();
      if (prior?.status === 'done' || prior?.status === 'error' ||
          (prior?.status === 'running' && receipt.status === 'pending')) continue;
      if (receipt.status === 'done' && (prior || !access.documents().some(d => d.version_id === receipt.version_id))) {
        published = true;
      }
      if (prior) known.set(receipt.operation_id, receipt);
      else incoming.push(receipt);
    }
    state.tasks = [...known.values(), ...incoming];
    if (published) access.recheck();
  }

  function poll() {
    if (timer !== undefined || state.checking || !state.tasks.some(active)) return;
    const delay = Math.max(retryAt - Date.now(), state.taskError ? 10000 : pollIntervalMs);
    timer = setTimeout(() => {
      timer = undefined;
      const pending = state.tasks.filter(active);
      if (pending.length === 1) void check(pending[0]);
      else if (pending.length) void loadTasks();
    }, delay);
  }

  function backoff(error: LibraryError) {
    retryAt = Math.max(retryAt, Date.now() + (error.retryAfterMs ?? 60000));
    cancelPoll();
  }

  function loadTasks() { return query(); }
  function check(job: Job) { return query(job); }

  async function query(job?: Job) {
    const kb = access.current();
    if (!kb || kb.role === 'viewer' || grant.signal.aborted || state.checking || Date.now() < retryAt) return;
    if (job && (!state.tasks.includes(job) || (!active(job) && job.status !== 'unknown'))) return;
    const { signal } = grant;
    cancelPoll();
    state.checking = true;
    state.taskError = '';
    try {
      const rows = job?.task_id ? [await api.task(kb, job.task_id, signal)] : await api.tasks(kb, signal, job?.operation_id);
      if (signal.aborted) return;
      if (job && (!rows.length || !matches(job, rows[0]))) throw new LibraryError();
      merge(rows);
    } catch (error) {
      if (signal.aborted) return;
      if (error instanceof LibraryError) {
        if (writerAccessChanged(error.status)) return;
        if (error.status === 429) backoff(error);
      }
      state.taskError = '暂时无法核对处理结果。';
    } finally {
      if (!signal.aborted) {
        state.checking = false;
        poll();
      }
    }
  }

  async function submit(items: Upload[], previous?: LibraryTask) {
    const kb = access.current();
    if (!kb || kb.role === 'viewer' || grant.signal.aborted || state.sending || !items.length || (previous && items.length !== 1) ||
        new Set(items.map(item => item.file.name)).size !== items.length || items.some(item => issue(item, previous))) return;
    const { signal } = grant;
    const batch: LocalTask[] = items.map(({file, target}) => ({
      task_id:null, operation_id:crypto.randomUUID(), filename:file.name, size_bytes:file.size, status:'sending',
      document_id:target?.document_id ?? null, expected_version:target?.version_id ?? null,
      version_id:null, chunk_count:null, retry_of:previous?.task_id ?? null, created_at:new Date().toISOString(), error:null,
    }));
    state.sending = true;
    state.tasks.unshift(...batch);
    try {
      for (const [index, job] of batch.entries()) {
        if (signal.aborted) return;
        try {
          const receipt = await api.upload(kb, items[index], job.operation_id, job.retry_of, signal);
          if (signal.aborted) return;
          if (!matches(job, receipt)) throw new LibraryError();
          merge([receipt]);
        } catch (error) {
          if (signal.aborted) return;
          const status = error instanceof LibraryError ? error.status : 0;
          if (writerAccessChanged(status)) return;
          if (error instanceof LibraryError && status === 429) backoff(error);
          const reason = status === 429 ? '请求过于频繁，请稍后重新上传。'
            : status === 409 ? '目标已变更，请核对目录。' : status === 413 ? '文件过大。'
            : status === 422 || status === 400 ? '文件或提交参数不符合要求。' : null;
          state.tasks = state.tasks.map(row => row.operation_id === job.operation_id && row.status === 'sending'
            ? { ...job, status:reason ? 'rejected' : 'unknown', error:reason } : row);
          if (status === 409) access.recheck();
        }
        poll();
      }
    } finally {
      if (!signal.aborted) state.sending = false;
    }
  }

  return state;
}
