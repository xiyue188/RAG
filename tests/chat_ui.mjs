// node --test tests/chat_ui.mjs (uses the installed frontend-vue dependencies)
import assert from 'node:assert/strict';
import { after, test } from 'node:test';
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = fileURLToPath(new URL('../frontend-vue/', import.meta.url));
const require = createRequire(new URL('../frontend-vue/package.json', import.meta.url));
const { ref } = require('vue');
const { createServer } = await import(pathToFileURL(require.resolve('vite/package.json').replace('package.json', 'dist/node/index.js')));
const vite = await createServer({
  root, configFile: false, envFile: false, resolve: { alias: { '@': root + 'src' } },
  server: { middlewareMode: true, watch: null, hmr: false }, optimizeDeps: { noDiscovery: true },
});
after(() => vite.close());
const { useChat } = await vite.ssrLoadModule('/src/composables/useChat.ts');
const { useSSEStream } = await vite.ssrLoadModule('/src/composables/useSSEStream.ts');
const { apiService } = await vite.ssrLoadModule('/src/services/api.ts');
globalThis.window = { setTimeout: () => 1, clearTimeout() {} };

const chunk = content => ({ type: 'answer_chunk', data: { content } });
const citations = { type: 'citations', data: { citations: [
  { number: 1, chunk_id: 'c1', content: 'one', file: 'a.md', relevance: 0 },
  { number: 2, chunk_id: 'c2', content: 'two', file: 'b.md' },
] } };
const done = (source = 'documents') => ({ type: 'done', data: {
  success: true, trace_id: 'trace-1', source, full_prompt: 'PRIVATE',
} });

function setup(t, stream) {
  const logs = ref([]), highlights = [];
  const chat = useChat(logs, ids => highlights.push(ids));
  t.mock.method(apiService, 'sendChatStream', stream);
  return { ...chat, logs, highlights, answer: () => chat.messages.value.at(-1) };
}

test('explicit error + rejection preserves partial text, clears evidence and logs only one failure', async t => {
  const c = setup(t, async (_q, _s, _r, emit) => {
    emit(chunk('A[1]')); emit(citations);
    emit({ type: 'error', data: { message: '处理失败', detail: 'PRIVATE' } });
    throw new Error('PRIVATE');
  });
  await c.sendMessage('Q');
  assert.equal(c.answer().content, 'A[1]');
  assert.equal(c.answer().status, 'failed');
  assert.deepEqual(c.highlights.at(-1), []);
  assert.ok(!c.answer().citationDetails?.length);
  assert.equal(c.logs.value.filter(l => l.type === 'error').length, 1);
  assert.doesNotMatch(JSON.stringify(c.logs.value), /PRIVATE/);
});

for (const [code, hint] of [['persistence', /未确认保存/], ['busy', /稍后再试/]]) {
  test(`${code}: give safe recovery guidance without rendering server details`, async t => {
    const c = setup(t, async (_q, _s, _r, emit) => {
      if (code === 'persistence') emit(chunk('草稿'));
      emit({ type: 'error', data: { code, message: 'PRIVATE' } });
      throw new Error('PRIVATE');
    });
    await c.sendMessage('Q');
    assert.equal(c.answer().status, 'failed');
    assert.match(c.answer().failureHint ?? '', hint);
    assert.doesNotMatch(JSON.stringify([c.messages.value, c.logs.value]), /PRIVATE/);
  });
}

test('new question cannot inherit COMPLETE while awaiting its first token', async t => {
  const { currentStatus } = useSSEStream();
  const c = setup(t, async (question, _s, _r, emit) => {
    if (question === 'A') { emit(chunk('ok')); emit(done()); }
    else emit({ type: 'connected', data: {} });
  });
  await c.sendMessage('A');
  assert.equal(currentStatus.value, 'COMPLETE');
  const next = c.sendMessage('B');
  assert.notEqual(currentStatus.value, 'COMPLETE');
  await next;
});

for (const reason of ['before first chunk', 'EOF', 'duplicate done', 'empty answer', 'invalid source', 'missing trace']) {
  test(`${reason}: no optimistic success or confirmed source`, async t => {
    const c = setup(t, async (_q, _s, _r, emit) => {
      if (reason === 'before first chunk') throw new Error('PRIVATE');
      emit(chunk(reason === 'empty answer' ? '  ' : 'partial'));
      if (reason === 'EOF') throw new Error('PRIVATE');
      const event = done(reason === 'invalid source' ? 'other' : 'general');
      if (reason === 'missing trace') delete event.data.trace_id;
      emit(event);
      if (reason === 'duplicate done') throw new Error('duplicate terminal');
    });
    await c.sendMessage('Q');
    assert.equal(c.answer().status, 'unconfirmed');
    assert.equal(c.answer().source, undefined);
    assert.equal(c.answer().traceId, undefined);
    assert.ok(!c.isThinking.value);
    assert.ok(!c.logs.value.some(l => l.type === 'success'));
    assert.doesNotMatch(JSON.stringify(c.logs.value), /PRIVATE/);
  });
}

for (const source of ['documents', 'general', 'disabled']) {
  test(`done: ${source} and trace belong to this answer, not the toggle`, async t => {
    const c = setup(t, async (_q, _s, _r, emit) => {
      emit(chunk('A[1]B[2]'));
      if (source === 'documents') emit(citations);
      emit(done(source));
    });
    if (source === 'disabled') c.toggleRag();
    await c.sendMessage('Q');
    assert.equal(c.answer().status, 'complete');
    assert.equal(c.answer().traceId, 'trace-1');
    assert.equal(c.answer().source, source);
    assert.equal(c.answer().content, 'A[1]B[2]');
    assert.deepEqual(c.highlights.at(-1), source === 'documents' ? ['c1', 'c2'] : []);
    if (source === 'documents') assert.equal(c.answer().citationDetails[0].relevance, 0);
    assert.doesNotMatch(JSON.stringify([c.messages.value, c.logs.value, c.lastPrompt?.value]), /PRIVATE/);
  });
}

for (const clear of [false, true]) {
  test(`${clear ? 'clear' : 'stop'} isolates old callbacks, new request and session`, async t => {
    const pending = [];
    const c = setup(t, (question, session, rag, emit, signal) => new Promise(resolve => {
      pending.push({ question, session, rag, emit, signal, resolve });
    }));
    const first = c.sendMessage('Q');
    const old = pending[0];
    old.emit(chunk('A')); old.emit(citations);
    await c.sendMessage('ignored');
    assert.equal(pending.length, 1);
    if (clear) c.clearChat(); else c.stopReceiving();
    assert.ok(old.signal.aborted);
    assert.ok(!c.isThinking.value);
    assert.deepEqual(c.highlights.at(-1), []);
    if (clear) assert.equal(c.messages.value.length, 0);
    else {
      assert.equal(c.answer().content, 'A');
      assert.equal(c.answer().status, 'stopped');
      c.toggleRag();
    }
    const next = clear ? c.sendMessage('new') : c.retryLast();
    const current = pending[1];
    assert.equal(current.session === old.session, !clear);
    assert.equal(current.question, clear ? 'new' : 'Q');
    assert.equal(current.rag, true);
    old.emit(chunk('late')); old.emit(done()); old.resolve(); await first;
    assert.ok(c.isThinking.value);
    assert.equal(c.answer().content, '');
    current.emit(chunk('B')); current.emit(done('general')); current.resolve(); await next;
    assert.equal(c.answer().content, 'B');
    assert.equal(c.answer().status, 'complete');
    assert.equal(new Set(c.messages.value.map(m => m.id)).size, c.messages.value.length);
  });
}


test('retrieval and rerank log counts use actual protocol fields', async () => {
  const { useSSEStream } = await vite.ssrLoadModule('/src/composables/useSSEStream.ts');
  const { eventToLog } = useSSEStream();
  const ranked = eventToLog({ type: 'rerank_done', data: { candidates: 16, top_k: 3 } });
  assert.match(ranked.message, /16.*3/);
  const retrieved = eventToLog({ type: 'retrieval_results', data: { results: [{ relevance: 0.82 }] } });
  assert.doesNotMatch(retrieved.message, /total: 0/);
});
