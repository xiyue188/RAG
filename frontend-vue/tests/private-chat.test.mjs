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
const { useSSEStream } = await vite.ssrLoadModule('/src/composables/useSSEStream.ts');
globalThis.window = { setTimeout: () => 1, clearTimeout() {} };

const connected = (id = 's1') => ({ type: 'connected', data: { session_id: id } });
const chunk = (content = 'Answer') => ({ type: 'answer_chunk', data: { content } });
const done = (trace = 't1', source = 'disabled') => ({
  type: 'done', data: { success: true, trace_id: trace, source },
});
const error = code => ({ type: 'error', data: { code, message: 'PRIVATE' } });
const frames = events => events.map(event => `data: ${JSON.stringify(event)}\n\n`).join('');
const stream = (...events) => new Response(frames(events),
  { headers: { 'Content-Type': 'text/event-stream' } });
const success = (session = 's1', trace = 't1') => stream(connected(session), chunk(), done(trace));
const failure = (status, detail) => Response.json({ detail }, { status });

function serve(t, ...responses) {
  const calls = [];
  t.mock.method(globalThis, 'fetch', async (url, init = {}) => {
    calls.push({ url, ...init, body: init.body && JSON.parse(init.body) });
    return responses.shift();
  });
  return calls;
}

function setup(ownerId = 'alice') {
  const logs = ref([]), highlights = [], callbacks = [];
  const chat = useChat(logs, ids => highlights.push(ids), {
    ownerId, onInvalid: () => callbacks.push('invalid'), onUnavailable: () => callbacks.push('unavailable'),
  });
  return { ...chat, logs, highlights, callbacks, answer: () => chat.lastAnswer.value };
}

for (const code of ['persistence', 'chat_unconfirmed', 'generation']) {
  test(`distinguish unconfirmed persistence from failed generation: ${code}`, async t => {
    serve(t, stream(connected(), chunk(), error(code)));
    const c = setup();
    await c.sendMessage('Q');
    assert.equal(c.answer().status, code === 'generation' ? 'failed' : 'unconfirmed');
  });
}

test('private POST binds the owner and only continues a confirmed server session', async t => {
  const calls = serve(t, success(), success('s1', 't2'), success('s2', 't3'));
  const c = setup();
  await c.sendMessage('Q');
  assert.deepEqual(calls[0].body, { question: 'Q', use_retrieval: false, enable_citation: false });
  assert.equal(c.answer().status, 'complete');
  assert.equal(c.answer().ragEnabled, false);
  assert.equal(c.answer().source, 'disabled');
  await c.sendMessage('Q2');
  assert.equal(c.answer().traceId, 't2');
  c.clearChat();
  assert.deepEqual(c.messages.value, []);
  assert.deepEqual(c.logs.value, []);
  assert.deepEqual(c.highlights.at(-1), []);
  assert.equal(c.currentStatus.value, 'IDLE');
  await c.sendMessage('Q3');
  assert.deepEqual(calls.map(r => r.body.session_id), [undefined, 's1', undefined]);
  for (const request of calls) {
    assert.equal(request.url, '/api/v1/chat/stream');
    assert.equal(request.method, 'POST');
    assert.equal(new Headers(request.headers).get('X-Workspace-User'), 'alice');
  }
});

test('private chat cannot request retrieval or silently run a document question', async t => {
  const calls = serve(t, success());
  const c = setup();
  assert.equal(c.isRagEnabled.value, false);
  c.toggleRag();
  assert.equal(c.isRagEnabled.value, false);
  await c.sendMessage('Docs', true);
  assert.equal(calls.length, 0);
  assert.deepEqual(c.messages.value, []);
});

test('private chat never publishes document results, citations or document answers', async t => {
  const hit = { type: 'retrieval_results', data: { results: [{ file: 'PRIVATE', relevance: 1 }] } };
  const sources = { type: 'citations', data: { citations: [{ file: 'PRIVATE', chunk_id: 'c1' }] } };
  serve(t, stream(connected(), hit, chunk(), sources, done('t1', 'documents')));
  const c = setup();
  await c.sendMessage('Q');
  assert.notEqual(c.answer().status, 'complete');
  assert.equal(c.currentRelevance.value, 0);
  assert.deepEqual(c.highlights.at(-1), []);
  assert.doesNotMatch(JSON.stringify([c.logs.value, c.messages.value]), /PRIVATE/);
});

for (const [name, events] of [
  ['missing ID', [chunk(), done()]],
  ['blank ID', [connected(' '), chunk(), done()]],
  ['conflicting IDs', [connected(), connected('other'), chunk(), done()]],
  ['contradictory done', [connected(), chunk(), { type: 'done', data: { ...done().data, session_id: 'other' } }]],
  ['blank text', [connected(), chunk('  '), done()]],
  ['failure', [connected(), chunk(), error('generation')]],
  ['duplicate receipt', [connected(), chunk(), done(), done()]],
]) {
  test(`private ${name} cannot establish a session`, async t => {
    const calls = serve(t, stream(...events), success('fresh', 't2'));
    const c = setup();
    await c.sendMessage('Q');
    assert.notEqual(c.answer().status, 'complete');
    assert.equal(c.answer().traceId, undefined);
    await c.sendMessage('New');
    assert.deepEqual(calls.map(r => r.body?.session_id), [undefined, undefined]);
    assert.equal(c.answer().traceId, 't2');
  });
}

test('a follow-up cannot change the confirmed session or reuse a previous trace', async t => {
  const calls = serve(t, success(), success('other', 't2'), success(), success('s1', 't3'));
  const c = setup();
  await c.sendMessage('Q');
  for (const q of ['conflict', 'old trace']) {
    await c.sendMessage(q);
    assert.notEqual(c.answer().status, 'complete');
    assert.equal(c.answer().traceId, undefined);
  }
  await c.sendMessage('Next');
  assert.deepEqual(calls.map(r => r.body.session_id), [undefined, 's1', 's1', 's1']);
  assert.equal(c.answer().traceId, 't3');
});

for (const [name, events] of [
  ['late connected', [chunk('PRIVATE'), connected(), done()]],
  ['changed session after text', [connected(), chunk('PRIVATE'), connected('other'), done()]],
]) {
  test(`${name} discards text with no reliable session binding`, async t => {
    serve(t, stream(...events));
    const c = setup();
    await c.sendMessage('Q');
    assert.notEqual(c.answer().status, 'complete');
    assert.equal(c.canRecover.value, false);
    assert.doesNotMatch(JSON.stringify([c.logs.value, c.messages.value]), /PRIVATE/);
  });
}

for (const [name, reply, expected] of [
  ['HTTP 401', () => new Response(null, { status: 401 }), ['invalid']],
  ['HTTP identity outage', () => failure(503, 'identity_unavailable'), ['unavailable']],
  ['SSE revocation', () => stream(connected(), chunk(), error('access_revoked')), ['invalid']],
  ['SSE identity outage', () => stream(connected(), chunk(), error('identity_unavailable')), ['unavailable']],
  ['other outage', () => failure(503, 'PRIVATE'), []],
  ['forbidden', () => failure(403, 'PRIVATE'), []],
]) {
  test(`private ${name} has a distinct outcome and no fallback request`, async t => {
    const calls = serve(t, reply());
    const c = setup();
    await c.sendMessage('Q');
    assert.deepEqual(c.callbacks, expected);
    assert.equal(c.isThinking.value, false);
    assert.equal(calls.length, 1);
    if (expected[0] === 'invalid') assert.deepEqual(c.messages.value, []);
    else assert.notEqual(c.answer().status, 'complete');
    assert.doesNotMatch(JSON.stringify([c.logs.value, c.messages.value]), /PRIVATE/);
  });
}

test('disposing aborts a pending stream, clears all state and ignores late identity failures', async t => {
  const pending = Promise.withResolvers();
  const calls = serve(t, success(), pending.promise, success('s2', 't2'));
  const a = setup();
  await a.sendMessage('Q');
  const reading = a.sendMessage('Q2');
  a.logs.value.push({ message: 'PRIVATE' });
  a.dispose();
  assert.equal(calls[1].signal.aborted, true);
  const b = setup('bob');
  await b.sendMessage('New');
  pending.resolve(failure(401, 'authentication_required'));
  await reading;
  await a.sendMessage('late');
  assert.equal(calls.length, 3);
  assert.equal(new Headers(calls[2].headers).get('X-Workspace-User'), 'bob');
  assert.deepEqual(a.messages.value, []);
  assert.deepEqual(a.logs.value, []);
  assert.deepEqual(a.callbacks, []);
  assert.equal(a.isThinking.value, false);
  assert.equal(a.currentStatus.value, 'IDLE');
  assert.equal(b.answer().traceId, 't2');
});

test('private idle timers are independent of other chats and the legacy shared status', async t => {
  const timers = new Map();
  let next = 0;
  t.mock.method(window, 'setTimeout', fn => { timers.set(++next, fn); return next; });
  t.mock.method(window, 'clearTimeout', id => timers.delete(id));
  const local = useSSEStream();
  local.updateStatusFromEvent('query_received');
  serve(t, success(), success('s2', 't2'));
  const a = setup(), b = setup('bob');
  await a.sendMessage('A');
  await b.sendMessage('B');
  assert.equal(timers.size, 2);
  a.dispose();
  assert.equal(timers.size, 1);
  assert.equal(b.currentStatus.value, 'COMPLETE');
  timers.values().next().value();
  assert.equal(b.currentStatus.value, 'IDLE');
  assert.equal(local.currentStatus.value, 'WAITING');
});

const pair = (question = 'Q', trace = 't1', content = 'Answer') => [
  { role: 'user', content: question, metadata: {} },
  { role: 'assistant', content, metadata: { trace_id: trace, run_id: 9 } },
];
const history = (rows, session = 's1') => Response.json({ session_id: session, history: rows });
const interrupted = () => stream(connected(), chunk('Ans'));
const accepted = (trace_id = 't1') => ({ type: 'connected', data: { session_id: 's1', trace_id } });
const run = fields => Response.json({ trace_id: 't1', status: 'ok', stage: 'complete', session_id: 's1', ...fields });

test('accepted run requires owner-checked status then matching history, with no inferred source', async t => {
  const calls = serve(t, stream(accepted(), chunk('Ans')), run(), history(pair()), success('s1', 't2'));
  const c = setup();
  await c.sendMessage('Q');
  assert.equal(c.answer().traceId, undefined);
  assert.equal(await c.recoverLast(), true);
  assert.deepEqual(calls.map(r => r.url), ['/api/v1/chat/stream', '/api/v1/runs/t1', '/api/v1/chat/history/s1']);
  for (const r of calls.slice(1)) {
    assert.equal(r.method, 'GET');
    assert.equal(r.mode, 'same-origin');
    assert.equal(r.cache, 'no-store');
    assert.equal(new Headers(r.headers).get('X-Workspace-User'), 'alice');
    assert.equal(r.signal, calls[1].signal);
    assert.equal(r.body, undefined);
  }
  assert.equal(c.answer().content, 'Answer');
  assert.equal(c.answer().traceId, 't1');
  assert.equal(c.answer().source, undefined);
  assert.equal(c.answer().status, 'complete');
  await c.sendMessage('Q2');
  assert.equal(calls[3].body.session_id, 's1');
});

test('unverified runs never read history or fall through to a model retry', async t => {
  const invalid = [
    ...['running', 'unknown', 'error', 'cancelled', undefined].map(status => run({ status })),
    run({ stage: 'accepted' }), run({ stage: undefined }),
    run({ trace_id: 'other' }), run({ trace_id: undefined }), run({ session_id: 'other' }), run({ session_id: null }),
    failure(404, 'resource_unavailable'), failure(500, 'PRIVATE'), new Response('PRIVATE'),
  ];
  const calls = serve(t, stream(accepted(), chunk('Ans')), ...invalid, run(), history(pair()));
  const c = setup();
  await c.sendMessage('Q');
  for (const [index] of invalid.entries()) {
    assert.equal(await c.recoverLast(), false);
    await c.retryLast();
    assert.equal(calls.length, index + 2);
    assert.equal(calls.at(-1).url, '/api/v1/runs/t1');
    assert.equal(c.answer().status, 'unconfirmed');
    assert.equal(c.answer().content, 'Ans');
    assert.equal(c.answer().traceId, undefined);
  }
  assert.equal(await c.recoverLast(), true);
  assert.deepEqual(c.callbacks, []);
  assert.doesNotMatch(JSON.stringify(c.logs.value), /PRIVATE/);
});

for (const traced of [true, false]) {
  test(`follow-up interrupted before connected ${traced ? 'cannot borrow a traced session' : 'preserves legacy history checks'}`, async t => {
    const calls = serve(t, stream(traced ? accepted() : connected(), chunk(), done()), stream(),
      history([...pair(), ...pair('same', 'other')]));
    const c = setup();
    await c.sendMessage('Q');
    assert.equal(c.answer().status, 'complete');
    assert.equal(c.answer().source, 'disabled');
    await c.sendMessage('same');
    assert.equal(await c.recoverLast(), !traced);
    assert.equal(c.answer().traceId, traced ? undefined : 'other');
    assert.equal(calls.length, traced ? 2 : 3);
  });
}

test('a repeated question recovers only its accepted run after every confirmed pair matches', async t => {
  const old = pair(), current = pair('same', 't3');
  const mismatches = [
    [...old, ...pair('same', 't2')], [...pair('Changed'), ...current], [...pair('Q', 't1', 'Changed'), ...current],
    [...old, ...pair('same', 't3', 'Changed')], [...old, ...pair('same', 't2'), ...current],
  ];
  const calls = serve(t, success(), stream(accepted('t2')), stream(accepted('t3'), chunk('Ans')),
    ...[...mismatches, [...old, ...current]].flatMap(rows => [run({ trace_id: 't3' }), history(rows)]));
  const c = setup();
  for (const text of ['Q', 'same', 'same']) await c.sendMessage(text);
  for (const [i] of mismatches.entries()) {
    assert.equal(await c.recoverLast(), false, `wrong turn ${i}`);
    assert.equal(c.answer().content, 'Ans');
  }
  assert.equal(await c.recoverLast(), true);
  assert.equal(c.answer().traceId, 't3');
  assert.equal(c.messages.value[3].status, 'unconfirmed');
  assert.ok(calls.slice(3).every((r, i) => r.url === (i % 2 ? '/api/v1/chat/history/s1' : '/api/v1/runs/t3')));
});

test('previously accepted traces cannot be reused even if the first attempt never finished', async t => {
  serve(t, stream(accepted(), chunk('Ans')), stream(accepted(), chunk(), done()));
  const c = setup();
  await c.sendMessage('Q');
  await c.sendMessage('Q');
  assert.notEqual(c.answer().status, 'complete');
  assert.equal(c.canRecover.value, false);
});

test('malformed accepted trace never falls back to legacy recovery', async t => {
  const invalid = [null, 42, '', ' ', ' t1', '.', '..', 'path/t1', 'x'.repeat(37), 't1\n'];
  const calls = serve(t, ...invalid.map(id => stream(accepted(id), chunk())));
  const c = setup();
  for (const id of invalid) {
    await c.sendMessage('Q');
    assert.equal(c.canRecover.value, false, `trace ${id}`);
    assert.equal(c.answer().traceId, undefined);
  }
  assert.equal(calls.length, invalid.length);
});

test('an accepted persistence error can recover, but a foreign error cannot select a run', async t => {
  const receipt = trace_id => ({ type: 'error', data: { code: 'persistence', trace_id } });
  const calls = serve(t, stream(accepted(), chunk(), receipt('t1')), run(), history(pair()),
    stream(accepted('t2'), chunk(), receipt('t1')));
  const c = setup();
  await c.sendMessage('Q');
  assert.equal(await c.recoverLast(), true);
  assert.equal(c.answer().failureHint, undefined);
  await c.sendMessage('Q2');
  assert.equal(c.canRecover.value, false);
  assert.equal(c.answer().traceId, undefined);
  assert.equal(calls.length, 4);
});

test('EOF leaves a provisional ID for owner-checked history only, never for a new POST', async t => {
  const calls = serve(t, interrupted(), success('s2', 't2'));
  const c = setup();
  await c.sendMessage('Q');
  assert.equal(c.answer().status, 'unconfirmed');
  assert.equal(c.canRecover.value, true);
  await c.sendMessage('new');
  assert.deepEqual(calls.map(r => r.body.session_id), [undefined, undefined]);
  assert.equal(c.canRecover.value, false);
  assert.equal(await c.recoverLast(), false);
});

test('history confirms an interrupted first turn in place, then a follow-up continues it', async t => {
  const calls = serve(t, interrupted(), history(pair()), success('s1', 't2'));
  const c = setup();
  await c.sendMessage('Q');
  assert.equal(await c.recoverLast(), true);
  assert.equal(calls[1].url, '/api/v1/chat/history/s1');
  assert.equal(calls[1].method, 'GET');
  assert.equal(calls[1].cache, 'no-store');
  assert.equal(new Headers(calls[1].headers).get('X-Workspace-User'), 'alice');
  assert.equal(c.messages.value.length, 2);
  assert.equal(c.answer().content, 'Answer');
  assert.equal(c.answer().status, 'complete');
  assert.equal(c.answer().traceId, 't1');
  assert.equal(c.answer().source, 'disabled');
  assert.equal(c.canRecover.value, false);
  assert.equal(new Set(c.logs.value.map(l => l.id)).size, c.logs.value.length);
  await c.sendMessage('Q2');
  assert.equal(calls[2].body.session_id, 's1');
  assert.equal(c.answer().traceId, 't2');
});

test('history requires the full confirmed trace sequence followed by one new matching turn', async t => {
  const old = pair(), current = pair('Q', 't2', 'Answer 2');
  const invalid = [
    history([...old, ...current], 'other'), history(old), history(current),
    history([...pair('Q', 'foreign'), ...current]), history([...old, ...old]),
    history([...old, ...pair('Q ', 't2')]), history([...old, ...pair('Q', ' ')]),
    history([...old, ...pair('Q', null)]), history([...old, ...pair('Q', 't2', '  ')]),
    history([...old, ...pair('Q', 't2', 'Different')]), history([...old, current[1], current[0]]),
    history([...old, ...current, ...pair('Q', 't3')]), history([...old, current[0]]),
    failure(404, 'conversation_unavailable'), failure(500, 'PRIVATE'), new Response('PRIVATE'),
  ];
  const calls = serve(t, success(), interrupted(), ...invalid, history([...old, ...current]));
  const c = setup();
  await c.sendMessage('Q');
  await c.sendMessage('Q');
  for (const [i] of invalid.entries()) {
    assert.equal(await c.recoverLast(), false, `counterexample ${i}`);
    assert.equal(c.answer().status, 'unconfirmed');
    assert.equal(c.answer().content, 'Ans');
    assert.equal(c.answer().traceId, undefined);
    assert.equal(c.canRecover.value, true);
  }
  assert.equal(await c.recoverLast(), true);
  assert.equal(c.answer().content, 'Answer 2');
  assert.equal(c.answer().traceId, 't2');
  assert.equal(calls.filter(r => r.method === 'POST').length, 2);
  assert.deepEqual(c.callbacks, []);
  assert.doesNotMatch(JSON.stringify(c.logs.value), /PRIVATE/);
});

function openStream(events, pull) {
  return new Response(new ReadableStream({
    start(controller) {
      controller.enqueue(new TextEncoder().encode(frames(events)));
    },
    pull,
  }, { highWaterMark: 0 }));
}

test('stopping an accepted stream retains its run for explicit verification only', async t => {
  const started = Promise.withResolvers();
  const calls = serve(t, openStream([accepted()], () => started.resolve()), run(), history(pair()));
  const c = setup();
  const reading = c.sendMessage('Q');
  await started.promise;
  c.stopReceiving();
  await reading;
  assert.equal(calls.length, 1);
  assert.equal(calls[0].signal.aborted, true);
  assert.equal(c.answer().status, 'stopped');
  assert.equal(await c.recoverLast(), true);
  assert.equal(calls[1].url, '/api/v1/runs/t1');
  assert.equal(c.answer().traceId, 't1');
});

for (const action of ['stopReceiving', 'clearChat', 'dispose']) {
  test(`${action} ignores a late run lookup even after another question starts`, async t => {
    const pending = Promise.withResolvers();
    const calls = serve(t, stream(accepted()), pending.promise, success('s2', 't2'));
    const c = setup();
    await c.sendMessage('Q');
    const reading = c.recoverLast();
    assert.equal(await c.recoverLast(), false);
    c[action]();
    assert.equal(calls[1].signal.aborted, true);
    await c.sendMessage('Q');
    pending.resolve(action === 'stopReceiving' ? run() : failure(401, 'authentication_required'));
    assert.equal(await reading, false);
    assert.deepEqual(c.callbacks, []);
    assert.equal(calls[1].url, '/api/v1/runs/t1');
    assert.equal(calls.length, action === 'dispose' ? 2 : 3);
    assert.equal(c.answer()?.traceId, action === 'dispose' ? undefined : 't2');
  });
}

for (const stop of [false, true]) {
  test(`${stop ? 'stop' : 'read error'} after done pins the provisional trace until history confirms it`, async t => {
    const nextRead = Promise.withResolvers();
    const response = openStream([connected(), chunk(), done()], controller => {
      nextRead.resolve();
      if (!stop) controller.error(new Error('connection reset'));
    });
    serve(t, response, history(pair('Q', 'wrong')), history(pair()));
    const c = setup();
    const reading = c.sendMessage('Q');
    await nextRead.promise;
    if (stop) c.stopReceiving();
    await reading;
    assert.equal(c.answer().traceId, undefined);
    assert.equal(await c.recoverLast(), false);
    assert.equal(c.answer().status, stop ? 'stopped' : 'unconfirmed');
    assert.equal(await c.recoverLast(), true);
    assert.equal(c.answer().traceId, 't1');
  });
}

for (const events of [[connected(), connected('other')], [connected(), chunk(), done()]]) {
  test(`revocation takes precedence over a prior ${events.at(-1).type} conflict`, async t => {
    serve(t, stream(...events, error('access_revoked')));
    const c = setup();
    await c.sendMessage('Q');
    assert.deepEqual(c.callbacks, ['invalid']);
    assert.deepEqual(c.messages.value, []);
    assert.equal(c.canRecover.value, false);
  });
}

test('a document receipt interrupted before EOF cannot turn into a private answer', async t => {
  serve(t, openStream([connected(), chunk(), done('t1', 'documents')], controller => controller.error(new Error())),
    history(pair()));
  const c = setup();
  await c.sendMessage('Q');
  assert.equal(await c.recoverLast(), false);
  assert.equal(c.answer().traceId, undefined);
});

for (const [name, previous] of [
  ['EOF', interrupted()],
  ['duplicate receipt', stream(connected(), chunk(), done('t2'), done('t2'))],
]) {
  test(`an earlier identical follow-up ending in ${name} cannot be mistaken for the retry`, async t => {
    serve(t, success(), previous, interrupted(), history([...pair(), ...pair('same', 't2')]));
    const c = setup();
    await c.sendMessage('Q');
    await c.sendMessage('same');
    await c.retryLast();
    assert.equal(await c.recoverLast(), false);
    assert.equal(c.answer().status, 'unconfirmed');
  });
}

for (const [name, result] of [
  ['unknown server ID', stream()],
  ['conflicting ID', stream(connected(), connected('other'))],
  ['explicit generation failure', stream(connected(), error('generation'))],
  ['duplicate receipt', stream(connected(), chunk(), done(), done())],
  ['empty completed answer', stream(connected(), chunk('  '), done())],
]) {
  test(`${name} cannot be upgraded by an unrelated history response`, async t => {
    const calls = serve(t, result, history(pair()));
    const c = setup();
    await c.sendMessage('Q');
    assert.equal(c.canRecover.value, false);
    assert.equal(await c.recoverLast(), false);
    assert.equal(calls.length, 1);
    assert.notEqual(c.answer().status, 'complete');
  });
}

test('an explicit stop keeps the provisional ID for a separate verification', async t => {
  const connectedRead = Promise.withResolvers();
  const calls = serve(t, openStream([connected()], () => connectedRead.resolve()), history(pair()));
  const c = setup();
  const reading = c.sendMessage('Q');
  await connectedRead.promise;
  c.stopReceiving();
  await reading;
  assert.equal(calls[0].signal.aborted, true);
  assert.equal(c.answer().status, 'stopped');
  assert.equal(c.canRecover.value, true);
  assert.equal(await c.recoverLast(), true);
  assert.equal(c.answer().traceId, 't1');
});

for (const action of ['clearChat', 'dispose']) {
  test(`${action} aborts pending history and ignores a late ${action === 'clearChat' ? 'success' : '401'}`, async t => {
    const pending = Promise.withResolvers();
    const calls = serve(t, interrupted(), pending.promise, success('s2', 't2'));
    const c = setup();
    await c.sendMessage('Q');
    const reading = c.recoverLast();
    assert.equal(await c.recoverLast(), false);
    c[action]();
    assert.equal(calls[1].signal.aborted, true);
    assert.equal(c.canRecover.value, false);
    if (action === 'clearChat') await c.sendMessage('New');
    pending.resolve(action === 'clearChat' ? history(pair()) : failure(401, 'authentication_required'));
    assert.equal(await reading, false);
    assert.deepEqual(c.callbacks, []);
    assert.equal(c.messages.value.length, action === 'clearChat' ? 2 : 0);
    if (action === 'clearChat') assert.equal(c.answer().traceId, 't2');
  });
}

test('history distinguishes an identity outage from an invalid session', async t => {
  serve(t, interrupted(), failure(503, 'identity_unavailable'), failure(401, 'authentication_required'));
  const c = setup();
  await c.sendMessage('Q');
  assert.equal(await c.recoverLast(), false);
  assert.equal(c.answer().status, 'unconfirmed');
  assert.deepEqual(c.callbacks, ['unavailable']);
  assert.equal(await c.recoverLast(), false);
  assert.deepEqual(c.callbacks, ['unavailable', 'invalid']);
  assert.deepEqual(c.messages.value, []);
  assert.equal(c.canRecover.value, false);
});
