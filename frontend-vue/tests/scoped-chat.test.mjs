import assert from 'node:assert/strict';
import { after, test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';
import { ref } from 'vue';

const root = fileURLToPath(new URL('../', import.meta.url));
const vite = await createServer({
  root, configFile: false, envFile: false, resolve: { alias: { '@': root + 'src' } },
  server: { middlewareMode: true, watch: null, hmr: false, ws: false }, optimizeDeps: { noDiscovery: true },
});
after(() => vite.close());
const { useChat } = await vite.ssrLoadModule('/src/composables/useChat.ts');
globalThis.window = { setTimeout: () => 1, clearTimeout() {} };

const connected = (id = 's1') => ({ type: 'connected', data: { session_id: id } });
const chunk = (content = '甲[1]乙[2]') => ({ type: 'answer_chunk', data: { content } });
const done = (source = 'documents', trace_id = 't1') => ({ type: 'done', data: { success: true, source, trace_id } });
const error = code => ({ type: 'error', data: { code, message: 'PRIVATE' } });
const hits = { type: 'retrieval_results', data: { method: 'hybrid', total: 2, results: [
  { rank: 1, file: '手记.pdf', category: 'course', relevance: 0.83, relevance_basis: 'cosine', retrieved_by: ['vector'] },
  { rank: 2, file: '附录.pdf', category: 'course', relevance: 0, relevance_basis: 'cosine', retrieved_by: ['bm25'] },
] } };
const citations = { type: 'citations', data: { citations: [
  { number: 1, chunk_id: 'v2_chunk_0', doc_id: 'doc_2', file: '附录.pdf', category: 'course', content: '第一段', relevance: 0 },
  { number: 2, chunk_id: 'v1_chunk_1', doc_id: 'doc_1', file: '手记.pdf', category: 'course', content: '第二段', relevance: 0.83 },
] } };
const frames = events => new TextEncoder().encode(events.map(event => `data: ${JSON.stringify(event)}\n\n`).join(''));
const stream = (...events) => new Response(frames(events), { headers: { 'Content-Type': 'text/event-stream' } });
const success = () => stream(connected(), hits, chunk(), citations, done());
const failure = (status, detail) => Response.json({ detail }, { status });

function setup(t, ...responses) {
  return setupWithRecheck(t, undefined, ...responses);
}

function setupWithRecheck(t, recheckScope, ...responses) {
  const scope = ref({ kb_id: 'course' });
  const logs = ref([]), highlights = [], callbacks = [], calls = [];
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    calls.push({ url, ...init, body: init.body && JSON.parse(init.body) });
    return responses.shift();
  });
  const chat = useChat(logs, ids => highlights.push(ids), {
    ownerId: 'alice', getScope: () => scope.value, recheckScope,
    onInvalid: () => callbacks.push('invalid'), onUnavailable: () => callbacks.push('unavailable'),
    onRevoked: () => callbacks.push('revoked'),
  });
  return { ...chat, scope, logs, highlights, callbacks, calls, answer: () => chat.lastAnswer.value };
}

test('selected documents use the account SSE protocol and publish the cited chunks in answer order', async t => {
  const bytes = frames([
    connected(), { type: 'resolved', data: { original: 'Q', resolved: 'PRIVATE' } },
    { type: 'retrieval_status', data: { status: 'searching' } },
    { type: 'hybrid_search_start', data: { method: 'hybrid', fusion: 'rrf', rrf_k: 60 } },
    hits, { type: 'retrieval_done', data: { num_documents: 2 } },
    { type: 'generation_start', data: { num_docs: 2 } }, chunk(), citations, done(),
  ]);
  const response = new Response(new ReadableStream({ start(controller) {
    for (const byte of bytes) controller.enqueue(Uint8Array.of(byte));
    controller.close();
  } }));
  const c = setup(t, response, stream(connected(), chunk('通用'), done('general', 't2')));
  c.scope.value.document_ids = ['d2', 'd1'];
  await c.sendMessage('Q');
  const request = c.calls[0];
  assert.equal(request.url, '/api/v1/chat/stream');
  assert.equal(request.method, 'POST');
  assert.equal(new Headers(request.headers).get('X-Workspace-User'), 'alice');
  assert.deepEqual(request.body, {
    question: 'Q', kb_id: 'course', document_ids: ['d2', 'd1'], use_retrieval: true, enable_citation: true,
  });
  assert.equal(c.isRagEnabled.value, true);
  assert.equal(c.answer().ragEnabled, true);
  assert.equal(c.answer().status, 'complete');
  assert.equal(c.answer().source, 'documents');
  assert.equal(c.answer().traceId, 't1');
  assert.equal(c.answer().content, '甲[1]乙[2]');
  assert.equal(c.currentRelevance.value, 0.83);
  assert.equal(c.relevanceBasis.value, 'cosine');
  assert.deepEqual(c.answer().citationDetails, [
    { number: 1, chunkId: 'v2_chunk_0', file: '附录.pdf', category: 'course', content: '第一段', relevance: 0 },
    { number: 2, chunkId: 'v1_chunk_1', file: '手记.pdf', category: 'course', content: '第二段', relevance: 0.83 },
  ]);
  assert.deepEqual(c.answer().citations, ['v2_chunk_0', 'v1_chunk_1']);
  assert.deepEqual(c.highlights.at(-1), c.answer().citations);
  assert.doesNotMatch(JSON.stringify(c.logs.value), /PRIVATE|第一段|第二段/);
  await c.sendMessage('Next');
  assert.deepEqual(c.calls[1].body, { ...request.body, question: 'Next', session_id: 's1' });
  assert.equal(c.answer().source, 'general');
  assert.deepEqual(c.highlights.at(-1), []);
  assert.equal(c.relevanceBasis.value, null);
});

test('whole library, empty selection and personal chat remain distinct with identical text', async t => {
  const c = setup(t, stream(connected(), hits, chunk('A'), done('general')),
    stream(connected('s2'), chunk('A'), done('general', 't2')),
    stream(connected('s3'), chunk('A'), done('disabled', 't3')));
  for (const [scope, source] of [[{ kb_id: 'course' }, 'general'], [{ kb_id: 'course', document_ids: [] }, 'general'],
    [undefined, 'disabled']]) {
    c.scope.value = scope;
    c.clearChat();
    await c.sendMessage('Q');
    assert.equal(c.answer().source, source);
    assert.equal(c.answer().citationDetails, undefined);
    assert.equal(c.isRagEnabled.value, !!scope);
  }
  assert.deepEqual(c.calls.map(r => r.body), [
    { question: 'Q', kb_id: 'course', use_retrieval: true, enable_citation: true },
    { question: 'Q', kb_id: 'course', document_ids: [], use_retrieval: true, enable_citation: true },
    { question: 'Q', use_retrieval: false, enable_citation: false },
  ]);
});

test('no downgrade via local toggle, explicit false or retry after scope loss', async t => {
  const c = setup(t, stream(connected(), error('generation')));
  c.toggleRag();
  await c.sendMessage('Q', false);
  assert.equal(c.calls.length, 0);
  await c.sendMessage('Q');
  c.scope.value = undefined;
  await c.retryLast();
  assert.equal(c.calls.length, 1);
  assert.equal(c.calls[0].body.kb_id, 'course');
});

for (const scope of [{ kb_id: '' }, { kb_id: 'course', document_ids: null },
  { kb_id: 'course', document_ids: ['x', 'x'] }, { kb_id: 'course', document_id: [] }]) {
  test(`invalid selection ${JSON.stringify(scope)} cannot broaden to whole library or personal chat`, async t => {
    const c = setup(t);
    c.scope.value = scope;
    await c.sendMessage('Q');
    assert.equal(c.calls.length, 0);
    assert.deepEqual(c.callbacks, ['revoked']);
  });
}

function cleared(c) {
  assert.deepEqual(c.messages.value, []);
  assert.deepEqual(c.logs.value, []);
  assert.deepEqual(c.highlights.at(-1), []);
  assert.equal(c.currentRelevance.value, 0);
  assert.equal(c.currentStatus.value, 'IDLE');
  assert.equal(c.canRecover.value, false);
  assert.equal(c.isThinking.value, false);
}

for (const [name, response] of [
  ['HTTP missing grant', failure(403, 'library_access_unavailable')],
  ['HTTP hidden selection', failure(404, 'conversation_unavailable')],
  ['HTTP changed version', failure(409, 'new_conversation_required')],
  ['SSE lost grant', stream(connected(), hits, chunk(), citations, error('library_access_revoked'))],
  ['SSE lost conversation', stream(error('conversation_unavailable'))],
  ['revocation after provisional done', stream(connected(), chunk(), done('documents', 't2'), error('library_access_revoked'))],
]) {
  test(`${name} clears protected data and permits a fresh chat without logging out`, async t => {
    const c = setup(t, success(), response, stream(connected('new'), chunk('B'), done('general', 't3')));
    await c.sendMessage('Q');
    await c.sendMessage('Next');
    assert.deepEqual(c.callbacks, ['revoked']);
    cleared(c);
    await c.retryLast();
    assert.equal(c.calls.length, 2);
    c.scope.value = { kb_id: 'other' };
    await c.sendMessage('New');
    assert.equal(c.calls[2].body.session_id, undefined);
    assert.equal(c.answer().traceId, 't3');
  });
}

for (const [name, response, callback, status, hint] of [
  ['HTTP 401', failure(401, 'authentication_required'), 'invalid'],
  ['expired login', stream(connected(), chunk(), error('access_revoked')), 'invalid'],
  ['identity gate', failure(503, 'identity_unavailable'), 'unavailable', 'failed'],
  ['identity recheck', stream(connected(), error('identity_unavailable')), 'unavailable', 'failed'],
  ['origin denied', failure(403, 'origin_denied'), null, 'failed'],
  ['server unavailable', failure(503, 'PRIVATE'), null, 'failed'],
  ['bad input', failure(422, [{ msg: 'PRIVATE' }]), null, 'failed'],
  ['busy', stream(error('busy')), null, 'failed', /稍后再试/],
  ['history', stream(error('history')), null, 'failed', /历史/],
  ['retrieval', stream(connected(), error('retrieval')), null, 'failed', /检索/],
  ['generation', stream(connected(), chunk(), error('generation')), null, 'failed', /生成/],
  ['persistence', stream(connected(), chunk(), citations, error('persistence')), null, 'unconfirmed', /未确认保存/],
  ['unconfirmed', stream(connected(), chunk(), error('chat_unconfirmed')), null, 'unconfirmed'],
]) {
  test(`${name} is classified without a fallback POST or an unconfirmed citation`, async t => {
    const c = setup(t, response);
    await c.sendMessage('Q');
    assert.deepEqual(c.callbacks, callback ? [callback] : []);
    if (callback === 'invalid') cleared(c);
    else {
      assert.equal(c.answer().status, status);
      assert.equal(c.answer().source, undefined);
      assert.equal(c.answer().citationDetails, undefined);
      assert.equal(c.canRecover.value, status === 'unconfirmed');
      if (hint) assert.match(c.answer().failureHint ?? '', hint);
      assert.doesNotMatch(JSON.stringify([c.logs.value, c.messages.value]), /PRIVATE|第一段/);
    }
    assert.equal(c.calls.length, 1);
    assert.equal(c.calls[0].body.use_retrieval, true);
  });
}

for (const [name, events] of [
  ['duplicate receipt', [connected(), chunk(), done(), done()]],
  ['wrong session', [connected(), chunk(), connected('other'), done()]],
  ['changed session after a hit', [connected(), hits, chunk(), connected('other'), done()]],
  ['conflicting done session', [connected(), hits, chunk(), { type: 'done', data: { ...done().data, session_id: 'other' } }]],
  ['unbound evidence', [hits, connected(), chunk(), done()]],
]) {
  test(`${name} never establishes a library session or a recoverable receipt`, async t => {
    const c = setup(t, stream(...events));
    await c.sendMessage('Q');
    assert.notEqual(c.answer()?.status, 'complete');
    assert.equal(c.answer()?.source, undefined);
    assert.equal(c.canRecover.value, false);
    assert.equal(c.currentRelevance.value, 0);
    assert.doesNotMatch(JSON.stringify(c.logs.value), /手记/);
  });
}

for (const [name, scope, events] of [
  ['retrieval switched off', { kb_id: 'course' }, [chunk(), done('disabled')]],
  ['document receipt on empty selection', { kb_id: 'course', document_ids: [] }, [chunk(), done()]],
  ['evidence on empty selection', { kb_id: 'course', document_ids: [] }, [hits, chunk(), citations, done('general')]],
]) {
  test(`${name} discards the out-of-scope body and requests a scope recheck`, async t => {
    const c = setup(t, stream(connected(), ...events));
    c.scope.value = scope;
    await c.sendMessage('Q');
    assert.deepEqual(c.callbacks, ['revoked']);
    cleared(c);
  });
}

test('a document response without inline citations does not turn retrieval hits into citations', async t => {
  const c = setup(t, stream(connected(), hits, chunk('A'), done()));
  await c.sendMessage('Q');
  assert.equal(c.answer().source, 'documents');
  assert.deepEqual(c.answer().citationDetails, []);
  assert.deepEqual(c.highlights.at(-1), []);
});

test('an interrupted selected question can only retry against the same documents', async t => {
  const c = setup(t, stream(connected(), chunk('甲')), stream(connected('fresh'), chunk(), citations, done()));
  c.scope.value.document_ids = ['d1', 'd2'];
  await c.sendMessage('Q');
  await c.retryLast();
  assert.equal(c.calls.length, 2);
  assert.deepEqual(c.calls[1].body, {
    question: 'Q', kb_id: 'course', document_ids: ['d1', 'd2'], use_retrieval: true, enable_citation: true,
  });
  assert.equal(c.answer().status, 'complete');
});

const history = (trace = 't1', content = '甲[1]乙[2]') => Response.json({ session_id: 's1', history: [
  { role: 'user', content: 'Q', metadata: {} },
  { role: 'assistant', content, metadata: { trace_id: trace, run_id: 9 } },
] });

const accepted = { type: 'connected', data: { session_id: 's1', trace_id: 't1' } };
const run = () => Response.json({ trace_id: 't1', status: 'ok', stage: 'complete', session_id: 's1' });

test('a strict insufficient receipt is a completed account answer', async t => {
  const c = setup(t, stream(accepted, chunk('本轮资料没有找到足够依据。'), done('insufficient')));
  await c.sendMessage('Q');
  assert.equal(c.answer().status, 'complete');
  assert.equal(c.answer().source, 'insufficient');
  assert.equal(c.answer().traceId, 't1');
  assert.equal(c.answer().content, '本轮资料没有找到足够依据。');
  assert.equal(c.canRecover.value, false);
});

test('an unknown done source preserves the accepted run for read-only recovery', async t => {
  const calls = setup(t, stream(accepted, chunk('Saved answer'), done('unexpected')),
    run(), history('t1', 'Saved answer complete'));
  await calls.sendMessage('Q');
  assert.equal(calls.answer().status, 'unconfirmed');
  assert.equal(calls.answer().content, 'Saved answer');
  assert.equal(calls.answer().traceId, undefined);
  assert.match(calls.answer().failureHint, /来源无效/);
  assert.equal(calls.canRecover.value, true);
  await calls.retryLast();
  assert.equal(calls.calls.length, 1);
  assert.equal(await calls.recoverLast(), true);
  assert.equal(calls.answer().status, 'complete');
  assert.equal(calls.answer().content, 'Saved answer complete');
  assert.equal(calls.answer().traceId, 't1');
  assert.equal(calls.answer().source, undefined);
  assert.deepEqual(calls.calls.map(request => request.url), [
    '/api/v1/chat/stream', '/api/v1/runs/t1', '/api/v1/chat/history/s1',
  ]);
});

test('a scoped run without done recovers only text after a fresh status and history check', async t => {
  const check = t.mock.fn(async () => true);
  const c = setupWithRecheck(t, check, stream(accepted, hits, chunk('甲'), citations),
    failure(404, 'resource_unavailable'), run(), failure(404, 'conversation_unavailable'), run(), history());
  c.scope.value.document_ids = ['d1'];
  await c.sendMessage('Q');
  assert.equal(await c.recoverLast(), false);
  assert.equal(check.mock.callCount(), 1);
  assert.equal(await c.recoverLast(), false);
  assert.equal(check.mock.callCount(), 2);
  assert.equal(await c.recoverLast(), true);
  assert.deepEqual(c.calls.slice(1).map(r => r.url), [
    '/api/v1/runs/t1', '/api/v1/runs/t1', '/api/v1/chat/history/s1', '/api/v1/runs/t1', '/api/v1/chat/history/s1',
  ]);
  assert.equal(c.answer().content, '甲[1]乙[2]');
  assert.equal(c.answer().source, undefined);
  assert.equal(c.answer().citationDetails, undefined);
  assert.deepEqual(c.highlights.at(-1), []);
});

test('a pending document receipt requires accepted trace, status, saved trace and exact text', async t => {
  const response = new Response(new ReadableStream({
    start(controller) { controller.enqueue(frames([accepted, hits, chunk(), citations, done()])); },
    pull(controller) { controller.error(new Error('connection reset')); },
  }, { highWaterMark: 0 }));
  const c = setup(t, response, run(), history('other'), run(), history('t1', '甲[1]乙[2] MORE'), run(), history());
  await c.sendMessage('Q');
  assert.equal(await c.recoverLast(), false);
  assert.equal(await c.recoverLast(), false);
  assert.equal(c.answer().traceId, undefined);
  assert.equal(c.answer().source, undefined);
  assert.deepEqual(c.highlights.at(-1), []);
  assert.equal(await c.recoverLast(), true);
  assert.equal(c.answer().source, 'documents');
  assert.deepEqual(c.highlights.at(-1), ['v2_chunk_0', 'v1_chunk_1']);
});

test('a foreign document receipt discards unbound content and cannot recover by its trace', async t => {
  const c = setup(t, stream(accepted, hits, chunk(), citations, done('documents', 't2')));
  await c.sendMessage('Q');
  assert.equal(await c.recoverLast(), false);
  assert.equal(c.answer().content, '');
  assert.equal(c.answer().source, undefined);
  assert.equal(c.currentRelevance.value, 0);
  assert.doesNotMatch(JSON.stringify(c.logs.value), /手记/);
  assert.deepEqual(c.highlights.at(-1), []);
  assert.equal(c.calls.length, 1);
});

for (const [status, code, callback, checks] of [
  [404, 'resource_unavailable', 'revoked', 1], [404, 'library_access_revoked', 'revoked', 0],
  [409, 'new_conversation_required', 'revoked', 0], [401, 'authentication_required', 'invalid', 0],
]) {
  test(`run lookup ${code} clears protected data and never falls back to history`, async t => {
    const check = t.mock.fn(async () => false);
    const c = setupWithRecheck(t, check, stream(accepted, hits, chunk(), citations), failure(status, code));
    await c.sendMessage('Q');
    assert.equal(await c.recoverLast(), false);
    assert.equal(check.mock.callCount(), checks);
    assert.deepEqual(c.callbacks, [callback]);
    cleared(c);
    assert.deepEqual(c.calls.map(r => r.url), ['/api/v1/chat/stream', '/api/v1/runs/t1']);
  });
}

test('a changed document selection invalidates a delayed run before requesting history', async t => {
  const pending = Promise.withResolvers();
  const c = setup(t, stream(accepted, hits, chunk()), pending.promise);
  c.scope.value.document_ids = ['d1'];
  await c.sendMessage('Q');
  const reading = c.recoverLast();
  c.scope.value.document_ids.pop();
  pending.resolve(run());
  assert.equal(await reading, false);
  cleared(c);
  assert.deepEqual(c.calls.map(r => r.url), ['/api/v1/chat/stream', '/api/v1/runs/t1']);
});

test('history without source confirms the text only, even after hits, markers and a citations event', async t => {
  const c = setup(t, stream(connected(), hits, chunk(), citations), history(),
    stream(connected(), chunk('Next'), done('general', 't2')));
  await c.sendMessage('Q');
  assert.equal(c.answer().status, 'unconfirmed');
  assert.equal(await c.recoverLast(), true);
  assert.equal(c.calls[1].url, '/api/v1/chat/history/s1');
  assert.equal(c.calls[1].method, 'GET');
  assert.equal(c.calls[1].cache, 'no-store');
  assert.equal(new Headers(c.calls[1].headers).get('X-Workspace-User'), 'alice');
  assert.equal(c.answer().traceId, 't1');
  assert.equal(c.answer().status, 'complete');
  assert.equal(c.answer().source, undefined);
  assert.equal(c.answer().citationDetails, undefined);
  assert.deepEqual(c.highlights.at(-1), []);
  await c.sendMessage('Next');
  assert.equal(c.calls[2].body.session_id, 's1');
  assert.equal(c.calls[2].body.kb_id, 'course');
});

for (const source of ['general', 'documents']) {
  test(`interrupted ${source} receipt requires the same saved trace and complete answer`, async t => {
    const response = new Response(new ReadableStream({
      start(controller) { controller.enqueue(frames([connected(), chunk(), ...(source === 'documents' ? [citations] : []), done(source)])); },
      pull(controller) { controller.error(new Error('connection reset')); },
    }, { highWaterMark: 0 }));
    const c = setup(t, response, history('other'), history('t1', '甲[1]乙[2] MORE'), history());
    await c.sendMessage('Q');
    assert.equal(c.canRecover.value, true);
    assert.equal(await c.recoverLast(), false);
    assert.equal(await c.recoverLast(), false);
    assert.equal(c.answer().source, undefined);
    assert.equal(c.answer().citationDetails, undefined);
    assert.equal(await c.recoverLast(), true);
    assert.equal(c.answer().source, source);
    assert.deepEqual(c.highlights.at(-1), source === 'documents' ? ['v2_chunk_0', 'v1_chunk_1'] : []);
  });
}

test('a scoped history denial clears all restricted content, including partial text', async t => {
  const c = setup(t, stream(connected(), hits, chunk()), failure(404, 'conversation_unavailable'));
  await c.sendMessage('Q');
  assert.equal(await c.recoverLast(), false);
  assert.deepEqual(c.callbacks, ['revoked']);
  cleared(c);
});

test('a scoped history 404 before commit allows another GET only after the scope is verified', async t => {
  const check = t.mock.fn(async () => true);
  const c = setupWithRecheck(t, check, stream(connected(), hits, chunk('甲')),
    failure(404, 'conversation_unavailable'), history());
  c.scope.value.document_ids = ['d1'];
  await c.sendMessage('Q');
  const original = c.answer();
  assert.equal(await c.recoverLast(), false);
  assert.equal(check.mock.callCount(), 1);
  assert.deepEqual(c.callbacks, []);
  assert.equal(c.answer(), original);
  assert.equal(c.answer().status, 'unconfirmed');
  assert.equal(c.answer().content, '甲');
  assert.equal(c.canRecover.value, true);
  assert.deepEqual(c.calls.map(r => r.method), ['POST', 'GET']);
  assert.equal(await c.recoverLast(), true);
  assert.equal(c.answer().traceId, 't1');
  assert.equal(c.answer().source, undefined);
  assert.deepEqual(c.calls.map(r => r.method), ['POST', 'GET', 'GET']);
});

for (const [result, recheck] of [
  ['denied', async () => false],
  ['unavailable', async () => { throw new Error('PRIVATE'); }],
]) {
  test(`scope recheck ${result} after history 404 clears the provisional answer`, async t => {
    const check = t.mock.fn(recheck);
    const c = setupWithRecheck(t, check, stream(connected(), hits, chunk()), failure(404, 'conversation_unavailable'));
    await c.sendMessage('Q');
    assert.equal(await c.recoverLast(), false);
    assert.equal(check.mock.callCount(), 1);
    assert.deepEqual(c.callbacks, ['revoked']);
    cleared(c);
    assert.equal(await c.recoverLast(), false);
    assert.equal(c.calls.length, 2);
  });
}

for (const verified of [true, false]) {
  test(`a late scope recheck (${verified}) cannot touch a new chat in the same library`, async t => {
    const started = Promise.withResolvers(), pending = Promise.withResolvers();
    const c = setupWithRecheck(t, () => { started.resolve(); return pending.promise; },
      stream(connected(), chunk()), failure(404, 'conversation_unavailable'),
      stream(connected('s2'), chunk('new'), done('general', 't2')));
    await c.sendMessage('Q');
    const reading = c.recoverLast();
    await Promise.race([started.promise, reading]);
    assert.equal(c.isThinking.value, true);
    assert.equal(c.canRecover.value, false);
    assert.equal(await c.recoverLast(), false);
    c.clearChat();
    await c.sendMessage('Next');
    pending.resolve(verified);
    assert.equal(await reading, false);
    assert.deepEqual(c.callbacks, []);
    assert.equal(c.answer().traceId, 't2');
    assert.equal(c.canRecover.value, false);
    assert.deepEqual(c.calls.map(r => r.method), ['POST', 'GET', 'POST']);
  });
}

test('stopping during a scope recheck cannot release an unverified answer for retry', async t => {
  const started = Promise.withResolvers(), pending = Promise.withResolvers();
  const c = setupWithRecheck(t, () => { started.resolve(); return pending.promise; },
    stream(connected(), hits, chunk()), failure(404, 'conversation_unavailable'));
  await c.sendMessage('Q');
  const reading = c.recoverLast();
  await Promise.race([started.promise, reading]);
  c.stopReceiving();
  assert.equal(c.canRecover.value, false);
  pending.resolve(true);
  assert.equal(await reading, false);
  cleared(c);
  assert.deepEqual(c.callbacks, []);
});

test('a positive recheck cannot retain an answer after an in-place selection change', async t => {
  const c = setupWithRecheck(t, async () => { c.scope.value.document_ids.pop(); return true; },
    stream(connected(), chunk()), failure(404, 'conversation_unavailable'));
  c.scope.value.document_ids = ['d1'];
  await c.sendMessage('Q');
  assert.equal(await c.recoverLast(), false);
  cleared(c);
  assert.deepEqual(c.callbacks, []);
});

test('question POST 404, explicit revocation and non-404 history denials bypass recheck', async t => {
  const check = t.mock.fn(async () => true);
  const c = setupWithRecheck(t, check, failure(404, 'conversation_unavailable'),
    stream(connected(), chunk()), failure(404, 'library_access_revoked'),
    stream(connected(), chunk()), failure(403, 'conversation_unavailable'));
  await c.sendMessage('Q');
  cleared(c);
  for (let i = 0; i < 2; i++) {
    await c.sendMessage('Q');
    assert.equal(await c.recoverLast(), false);
    cleared(c);
  }
  assert.deepEqual(c.callbacks, ['revoked', 'revoked', 'revoked']);
  assert.equal(check.mock.callCount(), 0);
});

test('personal chat still retries a missing history without invoking the library recheck', async t => {
  const check = t.mock.fn(async () => false);
  const c = setupWithRecheck(t, check, stream(connected(), chunk()), failure(404, 'conversation_unavailable'), history());
  c.scope.value = undefined;
  await c.sendMessage('Q');
  assert.equal(await c.recoverLast(), false);
  assert.equal(await c.recoverLast(), true);
  assert.equal(c.answer().source, 'disabled');
  assert.deepEqual(c.callbacks, []);
  assert.equal(check.mock.callCount(), 0);
});

for (const path of ['stream', 'history']) {
  test(`clearing before a late ${path} error cannot invalidate the next selection`, async t => {
    const pending = Promise.withResolvers();
    const check = t.mock.fn(async () => false);
    const c = setupWithRecheck(t, check, ...(path === 'history' ? [stream(connected(), chunk())] : []), pending.promise,
      stream(connected('s2'), chunk('new'), done('general', 't2')));
    if (path === 'history') await c.sendMessage('Q');
    const reading = path === 'history' ? c.recoverLast() : c.sendMessage('Q');
    const old = c.calls.at(-1);
    c.scope.value = { kb_id: 'other' };
    c.clearChat();
    assert.equal(old.signal.aborted, true);
    await c.sendMessage('next');
    pending.resolve(path === 'stream' ? failure(401, 'authentication_required') : failure(404, 'conversation_unavailable'));
    await reading;
    assert.equal(check.mock.callCount(), 0);
    assert.deepEqual(c.callbacks, []);
    assert.equal(c.answer().traceId, 't2');
    assert.equal(c.calls.at(-1).body.session_id, undefined);
    assert.equal(c.calls.at(-1).body.kb_id, 'other');
  });

  test(`in-place document changes cannot publish a pending ${path} or trigger a general retry`, async t => {
    const pending = Promise.withResolvers();
    const c = setup(t, ...(path === 'history' ? [stream(connected(), chunk())] : []), pending.promise);
    c.scope.value.document_ids = ['d1'];
    if (path === 'history') await c.sendMessage('Q');
    const reading = path === 'history' ? c.recoverLast() : c.sendMessage('Q');
    c.scope.value.document_ids.length = 0;
    pending.resolve(path === 'history' ? history() : success());
    await reading;
    await c.retryLast();
    cleared(c);
    assert.deepEqual(c.calls[0].body.document_ids, ['d1']);
    assert.equal(c.calls.filter(r => r.method === 'POST').length, 1);
  });
}
