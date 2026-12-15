import assert from 'node:assert/strict';
import { after, test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';
import { isRef, ref } from 'vue';

const root = fileURLToPath(new URL('../', import.meta.url));
const vite = await createServer({
  root, configFile: false, envFile: false, resolve: { alias: { '@': root + 'src' } },
  server: { middlewareMode: true, watch: null, hmr: false, ws: false }, optimizeDeps: { noDiscovery: true },
});
after(() => vite.close());
const { useChat } = await vite.ssrLoadModule('/src/composables/useChat.ts');
const { apiService } = await vite.ssrLoadModule('/src/services/api.ts');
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
  const workspace = {
    ownerId: 'alice', getScope: () => scope.value, recheckScope,
    onInvalid: () => callbacks.push('invalid'), onUnavailable: () => callbacks.push('unavailable'),
    onRevoked: () => callbacks.push('revoked'),
  };
  const chat = useChat(logs, ids => highlights.push(ids), workspace);
  return { ...chat, workspace, scope, logs, highlights, callbacks, calls, answer: () => chat.lastAnswer.value };
}

for (const [first, next] of [['strict', 'smart'], ['smart', 'strict']]) {
  test(`retry keeps ${first} while the next question uses ${next}`, async t => {
    const c = setup(t, failure(503, 'unavailable'), success(),
      stream(connected(), chunk(), done('documents', 't2')));
    let policy = first;
    c.workspace.getPolicy = () => policy;
    const sending = c.sendMessage('Q');
    policy = next;
    await sending;
    assert.equal(c.answer().status, 'failed');
    await c.retryLast();
    await c.sendMessage('Next');
    assert.deepEqual(c.calls.map(r => r.body.source_policy), first === 'strict'
      ? ['strict', 'strict', undefined] : [undefined, undefined, 'strict']);
    assert.deepEqual(c.messages.value.filter(m => m.role === 'ai').map(m => m.policy), [first, first, next]);
    assert.equal(c.calls[2].body.session_id, 's1');
  });
}

test('strict applies to an empty library selection but never to personal chat', async t => {
  const c = setup(t, stream(connected(), chunk(), done('insufficient')),
    stream(connected('s2'), chunk(), done('disabled', 't2')));
  c.workspace.getPolicy = () => 'strict';
  c.scope.value.document_ids = [];
  await c.sendMessage('Q');
  assert.equal(c.calls[0].body.source_policy, 'strict');
  assert.deepEqual(c.calls[0].body.document_ids, []);
  assert.equal(c.answer().policy, 'strict');
  c.clearChat();
  c.scope.value = undefined;
  await c.sendMessage('Q');
  assert.deepEqual(c.calls[1].body, { question: 'Q', use_retrieval: false, enable_citation: false });
  assert.equal(c.answer().policy, 'smart');
});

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
  assert.equal(c.answer().policy, 'smart');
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
  assert.equal(c.currentSessionId.value, undefined);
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

const history = (trace = 't1', content = '甲[1]乙[2]', fields = {}) => Response.json({ session_id: 's1', history: [
  { role: 'user', content: 'Q', metadata: {} },
  { role: 'assistant', content, metadata: { trace_id: trace, run_id: 9 } },
], ...fields });

const accepted = { type: 'connected', data: { session_id: 's1', trace_id: 't1' } };
const run = () => Response.json({ trace_id: 't1', status: 'ok', stage: 'complete', session_id: 's1' });

const saved = { question: 'Q', content: '甲[1]乙[2]', traceId: 't1' };
const subset = { kb_id: 'course', document_ids: ['d1'] };
const scopedFields = { scope: subset, scope_versions: { d1: 'v1' }, scope_member_id: 'grant1' };

for (const [name, scope, versions, memberId] of [
  ['personal', null, null, null], ['whole library', { kb_id: 'course' }, { d1: 'v1', d2: 'v2' }, null],
  ['subset', subset, { d1: 'v1' }, 'grant1'], ['empty', { kb_id: 'course', document_ids: [] }, {}, 'grant2'],
]) {
  test(`scoped history reads the ${name} scope, saved versions and membership together`, async t => {
    const c = setup(t, history('t1', saved.content, { scope, scope_versions: versions, scope_member_id: memberId }));
    const { signal } = new AbortController();
    const result = await apiService.getScopedHistory('s1', 'alice', signal);
    assert.deepEqual(result, { turns: [saved], scope: scope ?? undefined, versions, memberId });
    assert.equal(c.calls.length, 1);
    const request = c.calls[0];
    assert.equal(request.url, '/api/v1/chat/history/s1?include_scope=true');
    assert.equal(request.method, 'GET');
    assert.equal(request.cache, 'no-store');
    assert.equal(request.mode, 'same-origin');
    assert.equal(request.signal, signal);
    assert.equal(new Headers(request.headers).get('X-Workspace-User'), 'alice');
  });

  test(`restored ${name} follow-up uses exactly the original session and scope`, async t => {
    const c = setup(t, history('t1', saved.content, { scope, scope_versions: versions, scope_member_id: memberId }),
      stream(connected(), chunk('Next'), done(scope ? 'insufficient' : 'disabled', 't2')));
    const result = await apiService.getScopedHistory('s1', 'alice', new AbortController().signal);
    c.scope.value = result.scope;
    c.workspace.getPolicy = () => 'strict';
    assert.equal(c.restoreHistory('s1', result.turns, result.scope), true);
    assert.equal(c.calls.length, 1);
    assert.equal(c.currentSessionId.value, 's1');
    assert.equal(c.answer().ragEnabled, !!scope);
    assert.equal(c.answer().policy, undefined);
    assert.equal(c.answer().source, undefined);
    assert.equal(c.answer().citationDetails, undefined);
    await c.sendMessage('Next');
    assert.deepEqual(c.calls[1].body, {
      question: 'Next', session_id: 's1', use_retrieval: !!scope, enable_citation: !!scope,
      ...(scope && { ...scope, source_policy: 'strict' }),
    });
    assert.equal(c.answer().traceId, 't2');
    assert.equal(c.messages.value[1].policy, undefined);
  });
}

test('scoped history rejects a missing or inconsistent grant, selection, version map or conversation', async t => {
  const invalid = [
    { scope: undefined, scope_versions: null, scope_member_id: null },
    { scope_versions: undefined }, { scope_member_id: undefined },
    { scope: null, scope_versions: null }, { scope: null, scope_member_id: null },
    { scope: { kb_id: 'course', document_id: [] } }, { scope: { kb_id: 'course', document_ids: null } },
    { scope_versions: null }, { scope_versions: [] }, { scope_versions: { d1: '' } },
    { scope_versions: { d2: 'v1' } }, { scope_versions: { d1: 'v1', d2: 'v2' } },
    { scope_member_id: ' ' }, { scope_member_id: 1 }, { session_id: 'other' },
    { history: [{ role: 'user', content: 'incomplete' }] },
  ];
  setup(t, ...invalid.map(fields => history('t1', saved.content, { ...scopedFields, ...fields })));
  for (const fields of invalid) {
    await assert.rejects(apiService.getScopedHistory('s1', 'alice', new AbortController().signal), JSON.stringify(fields));
  }
});

test('scoped history retains access errors and ignores late responses after cancellation', async t => {
  const pending = Promise.withResolvers();
  const c = setup(t, failure(404, 'conversation_unavailable'), pending.promise);
  const controller = new AbortController();
  const read = () => apiService.getScopedHistory('s1', 'alice', controller.signal);
  await assert.rejects(read(), { code: 'conversation_unavailable' });
  const reading = read();
  controller.abort();
  pending.resolve(history('t1', saved.content, scopedFields));
  await assert.rejects(reading, { name: 'AbortError' });
  await assert.rejects(read(), { name: 'AbortError' });
  assert.equal(c.calls.length, 2);
});

test('current session is reactive and published only on confirmation, including read-only recovery', async t => {
  const c = setup(t, stream(accepted, chunk('甲')), run(), history(), success());
  assert.ok(isRef(c.currentSessionId));
  const session = c.currentSessionId;
  assert.equal(session.value, undefined);
  c.workspace.getPolicy = () => 'strict';
  await c.sendMessage('Q');
  assert.equal(session.value, undefined);
  c.workspace.getPolicy = () => 'smart';
  assert.equal(await c.recoverLast(), true);
  assert.equal(session.value, 's1');
  assert.equal(c.answer().policy, 'strict');
  assert.equal(c.calls[2].url, '/api/v1/chat/history/s1');
  c.clearChat();
  assert.equal(session.value, undefined);
  await c.sendMessage('Fresh');
  assert.equal(c.calls[3].body.session_id, undefined);
  assert.equal(session.value, 's1');
  c.dispose();
  assert.equal(session.value, undefined);
  assert.equal(c.restoreHistory('s1', [saved], c.scope.value), false);
});

test('restore replaces pending text and records every saved trace without replaying a question', async t => {
  const c = setup(t, stream(connected('old'), hits, chunk('partial')), stream(),
    stream(accepted, chunk('wrong'), done()));
  await c.sendMessage('Old');
  assert.equal(c.canRecover.value, true);
  const turns = [saved, { question: '二', content: '答二', traceId: 't2' }];
  assert.equal(c.restoreHistory('s1', turns, { kb_id: 'course' }), true);
  assert.equal(c.canRecover.value, false);
  assert.deepEqual(c.logs.value, []);
  assert.equal(c.currentRelevance.value, 0);
  assert.deepEqual(c.highlights.at(-1), []);
  assert.deepEqual(c.messages.value.map(m => [m.role, m.content, m.status, m.traceId]), [
    ['user', 'Q', undefined, undefined], ['ai', saved.content, 'complete', 't1'],
    ['user', '二', undefined, undefined], ['ai', '答二', 'complete', 't2'],
  ]);
  await c.retryLast();
  assert.equal(c.calls.length, 1);
  await c.sendMessage('No connected frame');
  assert.equal(c.canRecover.value, false);
  await c.sendMessage('Reused trace');
  assert.equal(c.answer().status, 'failed');
  assert.equal(c.answer().content, '');
  assert.equal(new Set(c.messages.value.map(m => m.id)).size, 8);
});

test('restore rejects changed scopes and snapshots a shared selection before follow-up', async t => {
  const c = setup(t);
  const whole = { kb_id: 'course' }, empty = { ...whole, document_ids: [] };
  for (const [selected, original] of [[whole, undefined], [undefined, whole], [whole, empty], [empty, whole],
    [subset, { ...whole, document_ids: ['d2'] }], [whole, { kb_id: 'other' }], [whole, { ...whole, document_id: [] }]]) {
    c.scope.value = selected;
    assert.equal(c.restoreHistory('s1', [saved], original), false);
    assert.equal(c.currentSessionId.value, undefined);
    assert.deepEqual(c.messages.value, []);
  }
  c.scope.value = structuredClone(subset);
  assert.equal(c.restoreHistory('s1', [saved], c.scope.value), true);
  c.scope.value.document_ids.pop();
  await c.sendMessage('Next');
  cleared(c);
  assert.equal(c.calls.length, 0);
});

test('restore rejects incomplete rounds, duplicate traces and traces that cannot be replayed', t => {
  const c = setup(t);
  for (const [id, turns] of [['..', [saved]], ['s1', []], ['s1', [saved, saved]],
    ['s1', [saved, { ...saved, traceId: '' }]], ['s1', [saved, { ...saved, traceId: 'bad/trace' }]]]) {
    assert.equal(c.restoreHistory(id, turns, c.scope.value), false);
    assert.deepEqual(c.messages.value, []);
    assert.equal(c.currentSessionId.value, undefined);
  }
});

test('late restore cannot replace an active request', async t => {
  const pending = Promise.withResolvers();
  const c = setup(t, pending.promise);
  const sending = c.sendMessage('New');
  assert.equal(c.restoreHistory('old', [saved], c.scope.value), false);
  pending.resolve(success());
  await sending;
  assert.equal(c.currentSessionId.value, 's1');
  assert.equal(c.messages.value[0].content, 'New');
});

test('a disconnected follow-up still requires the entire restored prefix and a new accepted trace', async t => {
  const nextRun = () => Response.json({ trace_id: 't2', status: 'ok', stage: 'complete', session_id: 's1' });
  const transcript = content => Response.json({ session_id: 's1', history: [
    { role: 'user', content: 'Q' }, { role: 'assistant', content, metadata: { trace_id: 't1' } },
    { role: 'user', content: 'Next' }, { role: 'assistant', content: '续答', metadata: { trace_id: 't2' } },
  ] });
  const c = setup(t, stream({ type: 'connected', data: { session_id: 's1', trace_id: 't2' } }, chunk('续')),
    nextRun(), transcript('different'), nextRun(), transcript(saved.content));
  assert.equal(c.restoreHistory('s1', [saved], c.scope.value), true);
  await c.sendMessage('Next');
  assert.equal(await c.recoverLast(), false);
  assert.equal(c.answer().status, 'unconfirmed');
  assert.equal(await c.recoverLast(), true);
  assert.equal(c.answer().content, '续答');
  assert.equal(c.answer().traceId, 't2');
  assert.deepEqual(c.calls.map(r => r.url), ['/api/v1/chat/stream', '/api/v1/runs/t2', '/api/v1/chat/history/s1',
    '/api/v1/runs/t2', '/api/v1/chat/history/s1']);
});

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
