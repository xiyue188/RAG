import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import test from 'node:test';

// Node 22.20 reads TypeScript directly; only the Vite runtime alias needs mapping.
const alias = registerHooks({
  resolve(id, context, next) {
    return next(id === '@/constants' ? new URL('../src/constants/index.ts', import.meta.url).href : id, context);
  },
});
const { apiService } = await import('../src/services/api.ts');
alias.deregister();

const encoder = new TextEncoder();
const frame = event => `data: ${JSON.stringify(event)}\n\n`;
const chunk = { type: 'answer_chunk', data: { content: '甲[1]乙[2]𠮷' } };
const citations = { type: 'citations', data: { citations: [
  { number: 1, chunk_id: 'c2', doc_id: 'd2', file: '甲.md', category: 'uploaded', content: '甲', relevance: 0 },
  { number: 2, chunk_id: 'c1', doc_id: 'd1', file: '乙.md', category: 'uploaded', content: '乙', relevance: 0.9 },
] } };
const done = { type: 'done', data: { success: true, trace_id: 't-1', source: 'documents' } };
const failure = { type: 'error', data: { code: 'generation', message: '回答生成失败' } };
const chat = (onEvent, signal) => apiService.sendChatStream('问题', 's-1', true, onEvent, signal);
const accepted = { type: 'connected', data: { session_id: 's-1', trace_id: 't-1' } };
const accountChat = (onEvent, pending) => apiService.sendChatStream(
  '问题', 's-1', true, onEvent, undefined, 'alice', pending, { kb_id: 'course' },
);

function response(...parts) {
  return new Response(new ReadableStream({
    start(controller) {
      for (const part of parts) controller.enqueue(typeof part === 'string' ? encoder.encode(part) : part);
      controller.close();
    },
  }), { headers: { 'Content-Type': 'text/event-stream' } });
}

function serve(t, ...parts) {
  const reply = response(...parts);
  t.mock.method(globalThis, 'fetch', async () => reply);
  return reply.body;
}

test('chat: every UTF-8 byte split preserves text, citation order and the CRLF terminal', async t => {
  const expected = [chunk, citations, done];
  const bytes = encoder.encode(expected.map(frame).join('').replaceAll('\n', '\r\n'));
  let parts;
  t.mock.method(globalThis, 'fetch', async () => response(...parts));
  for (let i = 0; i <= bytes.length; i++) {
    parts = [bytes.subarray(0, i), bytes.subarray(i)];
    const seen = [];
    await chat(event => seen.push(event));
    assert.deepEqual(seen, expected, `split at byte ${i}`);
  }
  parts = Array.from(bytes, byte => Uint8Array.of(byte));
  const seen = [];
  await chat(event => seen.push(event));
  assert.deepEqual(seen, expected);
});

test('account SSE binds the pending and final receipt to the accepted trace across byte splits', async t => {
  const events = [accepted, chunk, done];
  serve(t, ...Array.from(encoder.encode(events.map(frame).join('')), byte => Uint8Array.of(byte)));
  const seen = [];
  await accountChat(event => seen.push(event), (...args) => seen.push(args));
  assert.deepEqual(seen, [accepted, chunk, ['t-1', 'documents'], done]);
});

for (const [name, event] of [
  ['changed trace', { type: 'connected', data: { session_id: 's-1', trace_id: 't-2' } }],
  ['lost trace', { type: 'connected', data: { session_id: 's-1' } }],
  ['wrong done', { type: 'done', data: { ...done.data, trace_id: 't-2' } }],
  ['missing done trace', { type: 'done', data: { ...done.data, trace_id: undefined } }],
  ['wrong error', { type: 'error', data: { ...failure.data, trace_id: 't-2' } }],
  ['missing error trace', failure],
]) {
  test(`account SSE rejects ${name} before delivering a terminal or pending receipt`, async t => {
    serve(t, ...[accepted, chunk, event, done].map(frame));
    const seen = [];
    await assert.rejects(accountChat(e => seen.push(e), (...args) => seen.push(args)), { code: 'invalid_stream' });
    assert.deepEqual(seen, [accepted, chunk]);
  });
}

test('account SSE delivers a matching failure and prioritizes access loss over trace conflicts', async t => {
  const failed = { type: 'error', data: { ...failure.data, trace_id: 't-1' } };
  const revoked = { type: 'error', data: { code: 'access_revoked', trace_id: 'other' } };
  const replies = [response(frame(accepted), frame(failed)), response(frame(accepted), frame(done), frame(revoked))];
  t.mock.method(globalThis, 'fetch', async () => replies.shift());
  const seen = [];
  await assert.rejects(accountChat(e => seen.push(e)), /回答生成失败/);
  assert.deepEqual(seen, [accepted, failed]);
  await assert.rejects(accountChat(() => {}), { code: 'access_revoked' });
});

test('chat: comments, SSE metadata, optional space and multiline data', async t => {
  serve(t, ': heartbeat\r\n\r\nid: 1\nevent: message\ndata:{"type":"answer_chunk",\r\n',
    ': keepalive\ndata: "data":{"content":"甲[1]乙[2]𠮷"}}\n\n', frame(done), ': end\n\n');
  const seen = [];
  await chat(event => seen.push(event));
  assert.deepEqual(seen, [chunk, done]);
});

test('chat: keep POST contract, pass signal and expose only the public done fields', async t => {
  const { signal } = new AbortController();
  const terminal = { ...done.data, source: 'disabled' };
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    assert.equal(url, '/api/v1/chat/stream');
    assert.equal(init.method, 'POST');
    assert.equal(init.signal, signal);
    assert.deepEqual(JSON.parse(init.body), {
      question: '问题', session_id: 's-1', use_retrieval: false, enable_citation: true,
    });
    return response(frame(chunk), frame({ type: 'done', data: { ...terminal, full_prompt: 'private', run_id: 1 } }));
  });
  const seen = [];
  await apiService.sendChatStream('问题', 's-1', false, event => seen.push(event), signal);
  assert.deepEqual(seen, [chunk, { type: 'done', data: terminal }]);
});

test('chat: a four-argument caller still receives a general answer', async t => {
  const general = { type: 'done', data: { ...done.data, source: 'general' } };
  serve(t, frame(chunk) + frame(general));
  const seen = [];
  await apiService.sendChatStream('问题', 's-1', true, event => seen.push(event));
  assert.deepEqual(seen, [chunk, general]);
});

test('chat: text is delivered immediately but a read failure after done prevents confirmation', async t => {
  const reason = new Error('connection reset');
  const seen = [];
  const body = new ReadableStream({
    start(stream) { stream.enqueue(encoder.encode(frame(chunk) + frame(done))); },
    pull(stream) {
      assert.deepEqual(seen, [chunk]);
      stream.error(reason);
    },
  }, { highWaterMark: 0 });
  t.mock.method(globalThis, 'fetch', async () => new Response(body));
  await assert.rejects(chat(event => seen.push(event)), error => error === reason);
  assert.deepEqual(seen, [chunk]);
  assert.equal(body.locked, false);
});

for (const [name, parts] of [
  ['bare EOF', []],
  ['partial answer then EOF', [frame(chunk)]],
  ['incomplete terminal', [frame(chunk), frame(done).trimEnd() + '\n']],
  ['duplicate done', [frame(chunk) + frame(done), frame(done)]],
  ['done then error', [frame(chunk) + frame(done) + frame(failure)]],
  ['late text', [frame(chunk) + frame(done), frame(chunk)]],
  ['truncated tail', [frame(chunk) + frame(done), 'data: {']],
  ['truncated UTF-8', [frame(chunk) + frame(done), Uint8Array.of(0xe4, 0xb8)]],
]) {
  test(`chat: ${name} never publishes success`, async t => {
    const body = serve(t, ...parts);
    const seen = [];
    await assert.rejects(chat(event => seen.push(event)));
    assert.deepEqual(seen, parts.length ? [chunk] : []);
    assert.equal(body.locked, false);
  });
}

for (const [name, bad] of [
  ['invalid JSON', 'data: {private\n\n'],
  ['invalid field', 'bad-frame\n\n'],
  ['empty data', 'data:\n\n'],
  ['missing type', frame({ data: {} })],
  ['missing data', frame({ type: 'answer_chunk' })],
  ['invalid data', frame({ type: 'answer_chunk', data: [] })],
  ['invalid content', frame({ type: 'answer_chunk', data: { content: 42 } })],
  ['invalid event name', frame({ type: 'error ', data: { message: 'private' } })],
  ['invalid UTF-8', Uint8Array.of(0xff, 10, 10)],
  ['upload terminal', frame({ type: 'all_complete', data: { total: 1, success: 1, failed: 0 } })],
]) {
  test(`chat: ${name} stops delivery without leaking the frame`, async t => {
    const log = t.mock.method(console, 'error', () => {});
    serve(t, frame(chunk), bad, frame(done));
    const seen = [];
    await assert.rejects(chat(event => seen.push(event)), error => !error.message.includes('private'));
    assert.deepEqual(seen, [chunk]);
    assert.equal(log.mock.callCount(), 0);
  });
}

for (const [field, value] of [
  ['success', 1], ['success', false], ['trace_id', undefined], ['trace_id', ' '],
  ['trace_id', 1], ['source', 'model'], ['source', undefined],
]) {
  test(`chat: invalid done.${field} = ${value} is not a receipt`, async t => {
    serve(t, frame(chunk), frame({ type: 'done', data: { ...done.data, [field]: value } }));
    const seen = [];
    await assert.rejects(chat(event => seen.push(event)));
    assert.deepEqual(seen, [chunk]);
  });
}

for (const prefix of [[], [chunk]]) {
  test(`chat: error after ${prefix.length} chunks is delivered once and rejects`, async t => {
    serve(t, ...prefix.map(frame), frame(failure), prefix.length ? frame(failure) + frame(done) : '');
    const seen = [];
    await assert.rejects(chat(event => seen.push(event)), /回答生成失败/);
    assert.deepEqual(seen, [...prefix, failure]);
  });
}

test('chat: a callback exception stops the reader and survives cleanup failure', async t => {
  const failure = new Error('callback failed');
  const cancel = t.mock.fn(() => { throw new Error('cancel failed'); });
  const body = new ReadableStream({
    start(controller) {
      controller.enqueue(encoder.encode(frame(chunk) + frame(done)));
      controller.enqueue(encoder.encode(': heartbeat\n\n'));
      controller.close();
    },
    cancel,
  });
  t.mock.method(globalThis, 'fetch', async () => new Response(body));
  const onEvent = t.mock.fn(() => { throw failure; });
  await assert.rejects(chat(onEvent), error => error === failure);
  assert.equal(onEvent.mock.callCount(), 1);
  assert.equal(cancel.mock.callCount(), 1);
  assert.equal(body.locked, false);
});

test('chat: terminal callback failures are not mistaken for JSON errors', async t => {
  serve(t, frame(chunk), frame(done));
  const reason = new Error('receipt handler');
  await assert.rejects(chat(event => {
    if (event.type === 'done') throw reason;
  }), error => error === reason);
});

test('chat: abort before sending makes no request', async t => {
  const fetch = t.mock.method(globalThis, 'fetch', async () => response(frame(done)));
  await assert.rejects(chat(assert.fail, AbortSignal.abort()), { name: 'AbortError' });
  assert.equal(fetch.mock.callCount(), 0);
});

test('chat: abort during callback discards even a terminal in the same byte packet', async t => {
  const controller = new AbortController();
  const body = serve(t, frame(chunk) + frame(done));
  const seen = [];
  await assert.rejects(chat(event => {
    seen.push(event);
    controller.abort();
  }, controller.signal), { name: 'AbortError' });
  assert.deepEqual(seen, [chunk]);
  assert.equal(body.locked, false);
});

test('chat: abort interrupts a pending read without waiting for more bytes', async t => {
  const controller = new AbortController();
  const cancel = t.mock.fn();
  const body = new ReadableStream({
    pull(stream) {
      controller.abort();
      // A broken reader must fail this test instead of hanging the suite.
      setImmediate(() => { if (!cancel.mock.callCount()) stream.close(); });
    },
    cancel,
  }, { highWaterMark: 0 });
  t.mock.method(globalThis, 'fetch', async () => new Response(body));
  await assert.rejects(chat(assert.fail, controller.signal), { name: 'AbortError' });
  assert.equal(cancel.mock.callCount(), 1);
  assert.equal(body.locked, false);
});

const file = new File(['正文'], '甲.md');
const uploaded = { type: 'upload_complete', data: {
  filename: '甲.md', success: true, document_id: 'doc-1', version_id: 'v2', chunk_count: 3,
} };
const failed = { type: 'error', data: { filename: '甲.md', stage: 'ingestion', message: '版本冲突' } };
const skipped = { type: 'file_skipped', data: { filename: '甲.md', reason: '已跳过' } };
const successBatch = { type: 'all_complete', data: { total: 1, success: 1, failed: 0 } };
const failedBatch = { type: 'all_complete', data: { total: 1, success: 0, failed: 1 } };

test('upload: new document with one chunk has a valid receipt', async t => {
  const first = { ...uploaded, data: { ...uploaded.data, chunk_count: 1 } };
  serve(t, frame(first), frame(successBatch));
  const seen = [];
  await apiService.uploadDocumentsStream(file, event => seen.push(event));
  assert.deepEqual(seen, [first, successBatch]);
});

for (const [field, value] of [
  ['document_id', undefined], ['document_id', ''], ['document_id', '  '], ['document_id', 7],
  ['version_id', undefined], ['version_id', ''], ['version_id', '\t'], ['version_id', true],
  ['chunk_count', undefined], ['chunk_count', 0], ['chunk_count', -1], ['chunk_count', 1.5],
  ['chunk_count', '1'], ['chunk_count', true], ['chunk_count', Number.MAX_SAFE_INTEGER + 1],
]) {
  test(`upload: reject invalid receipt ${field} = ${JSON.stringify(value)} before any success callback`, async t => {
    const invalid = { ...uploaded, data: { ...uploaded.data, [field]: value } };
    serve(t, frame(invalid), frame(successBatch));
    const seen = [];
    await assert.rejects(apiService.uploadDocumentsStream(file, event => seen.push(event)));
    assert.deepEqual(seen, []);
  });
}

for (const [name, fields] of [
  ['different target', { document_id: 'doc-2' }],
  ['unchanged version', { version_id: 'v1' }],
  ['padded old version', { version_id: ' v1 ' }],
]) {
  test(`upload: reject replacement with ${name} even if counts agree`, async t => {
    const invalid = { ...uploaded, data: { ...uploaded.data, ...fields } };
    serve(t, frame(invalid), frame(successBatch));
    const seen = [];
    await assert.rejects(apiService.uploadDocumentsStream(file, event => seen.push(event), {
      document_id: 'doc-1', expected_version: 'v1',
    }));
    assert.deepEqual(seen, []);
  });
}

test('upload: single file and replacement preconditions survive streamed progress', async t => {
  const expected = [
    { type: 'upload_start', data: { total_files: 1 } },
    { type: 'embedding_progress', data: { percentage: 100, filename: file.name } },
    uploaded, successBatch,
  ];
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    assert.equal(url, '/api/v1/documents/upload/stream?document_id=doc-1&expected_version=v1');
    assert.equal(init.method, 'POST');
    assert.deepEqual(init.body.getAll('files'), [file]);
    const bytes = encoder.encode(expected.map(frame).join('').replaceAll('\n', '\r\n'));
    return response(...Array.from(bytes, byte => Uint8Array.of(byte)));
  });
  const seen = [];
  await apiService.uploadDocumentsStream(file, event => seen.push(event), {
    document_id: 'doc-1', expected_version: 'v1',
  });
  assert.deepEqual(seen, expected);
});

for (const result of [failed, skipped]) {
  test(`upload: ${result.type} is a file result; Vue receives the failure summary too`, async t => {
    serve(t, frame(result), frame(failedBatch));
    const seen = [];
    await apiService.uploadDocumentsStream(file, event => seen.push(event));
    assert.deepEqual(seen, [result, failedBatch]);
  });
}

test('upload: async callback rejection stops delivery before all_complete', async t => {
  const reason = new Error('callback failed');
  const body = serve(t, frame(uploaded) + frame(successBatch));
  const seen = [];
  await assert.rejects(apiService.uploadDocumentsStream(file, async event => {
    seen.push(event.type);
    throw reason;
  }), error => error === reason);
  assert.deepEqual(seen, ['upload_complete']);
  assert.equal(body.locked, false);
});

for (const [name, events] of [
  ['missing all_complete', [uploaded]],
  ['error before EOF', [failed]],
  ['missing file success', [successBatch]],
  ['missing file failure', [failedBatch]],
  ['wrong filename', [{ ...uploaded, data: { ...uploaded.data, filename: '乙.md' } }, successBatch]],
  ['false success', [{ ...uploaded, data: { ...uploaded.data, success: false } }, successBatch]],
  ['duplicate upload_complete', [uploaded, uploaded, successBatch]],
  ['contradictory file results', [failed, uploaded, successBatch]],
  ['error counted as success', [failed, successBatch]],
  ['success counted as error', [uploaded, failedBatch]],
  ['extra file', [uploaded, { ...successBatch, data: { total: 2, success: 1, failed: 1 } }]],
  ['inconsistent count', [uploaded, { ...successBatch, data: { total: 1, success: 1, failed: 1 } }]],
  ['duplicate all_complete', [uploaded, successBatch, successBatch]],
  ['wrong terminal', [uploaded, done, successBatch]],
]) {
  test(`upload: ${name} cannot confirm the batch`, async t => {
    serve(t, ...events.map(frame));
    const seen = [];
    await assert.rejects(apiService.uploadDocumentsStream(file, event => seen.push(event.type)));
    assert.ok(!seen.includes('all_complete'));
  });
}
