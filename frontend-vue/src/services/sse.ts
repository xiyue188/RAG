import type { SSEEvent } from '@/types';

async function* readLines(response: Response, signal?: AbortSignal) {
  const reader = response.body?.getReader();
  if (!reader) throw new Error('无法读取 SSE 响应');

  const decoder = new TextDecoder('utf-8', { fatal: true });
  let line = '';
  let afterCR = false;
  let finished = false;
  const cancel = () => {
    if (finished) return;
    finished = true;
    // 清理失败不能覆盖解析、回调或取消的原始异常。
    void reader.cancel(signal?.reason).catch(() => {});
  };
  signal?.addEventListener('abort', cancel, { once: true });
  try {
    signal?.throwIfAborted();
    while (true) {
      const { done, value } = await reader.read();
      signal?.throwIfAborted();
      if (done) break;

      // CR/LF 不会出现在 UTF-8 多字节字符内部。逐行解码，坏字节不影响同包前面的完整事件。
      let start = 0;
      for (let i = 0; i < value.length; i++) {
        const skipLF = afterCR && value[i] === 10;
        afterCR = value[i] === 13;
        if (!afterCR && value[i] !== 10) continue;
        if (!skipLF) {
          yield line + decoder.decode(value.subarray(start, i));
          signal?.throwIfAborted();
          line = '';
        }
        start = i + 1;
      }
      line += decoder.decode(value.subarray(start), { stream: true });
    }
    finished = true;
    if (line + decoder.decode()) throw new Error('SSE 行未完整接收');
  } finally {
    signal?.removeEventListener('abort', cancel);
    cancel();
    reader.releaseLock();
  }
}

function parseEvent(payload: string): SSEEvent {
  let event: SSEEvent;
  try {
    event = JSON.parse(payload);
  } catch {
    // JSON.parse 的异常可能包含原文，不能透传给界面或日志。
    throw new Error('SSE 事件不是有效 JSON');
  }
  if (typeof event?.type !== 'string' || !/^[a-z][a-z0-9_]*$/.test(event.type) ||
      !event.data || typeof event.data !== 'object' || Array.isArray(event.data)) {
    throw new Error('SSE 事件格式错误');
  }
  return event;
}

export async function* readSSE(response: Response, signal?: AbortSignal) {
  const data: string[] = [];
  for await (const line of readLines(response, signal)) {
    if (!line) {
      if (data.length) {
        yield parseEvent(data.join('\n'));
        data.length = 0;
      }
    } else if (line.startsWith('data:')) {
      data.push(line.slice(line[5] === ' ' ? 6 : 5));
    } else if (!line.startsWith(':') && !/^(event|id|retry):/.test(line)) {
      throw new Error('无法识别的 SSE 字段');
    }
  }
  if (data.length) throw new Error('SSE 事件未完整接收');
}
