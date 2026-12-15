import assert from 'node:assert/strict';
import test from 'node:test';
import { isReactive } from 'vue';
import { useLibraries } from '../src/composables/useLibraries.ts';
import { libraryApi, LibraryError } from '../src/services/libraries.ts';

const base = '/api/v1/libraries';
const a = { kb_id: 'a', name: '手记', role: 'owner' };
const b = { kb_id: 'b', name: '手记', role: 'viewer', member_id: '52d37ec6-ba85-48b1-a561-ef119c36ee72' };
const first = { document_id: 'd1', filename: '笔记.pdf', version_id: 'v1', chunk_count: 2 };
const second = { document_id: 'd2', filename: '附录.pdf', version_id: 'v2', chunk_count: 1 };
const other = { ...first, document_id: 'd3', version_id: 'v3' };
const owner = { member_id: null, username: 'alice', role: 'owner' };
const bob = { member_id: '2a5abaf5-4148-40da-a503-3dc2e82bf69c', username: 'bob', role: 'viewer' };
const account = { account_id: 'Ac37dbbf-2335-44fd-81d0-5186db48094a' };
const grant = { member_id: bob.member_id };
const list = (...libraries) => Response.json({ libraries });
const docs = (...documents) => Response.json({ documents });
const grantedDocs = (member_id, ...documents) => Response.json({ member_id, documents });
const people = (...members) => Response.json({ members });
const failure = status => Response.json({ detail: 'PRIVATE' }, { status });
const tick = () => new Promise(resolve => setImmediate(resolve));

function fixture(t, id = 'alice-id') {
  const queue = [], calls = [], events = [], unexpected = [];
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    calls.push({ url, ...init, body: init.body && JSON.parse(init.body) });
    if (!queue.length) unexpected.push(`${init.method} ${url}`);
    return queue.shift();
  });
  const lib = useLibraries(id, () => events.push('invalid'), () => events.push('reset'));
  t.after(() => {
    assert.deepEqual(unexpected, []);
    for (const call of calls) {
      assert.equal(new Headers(call.headers).get('X-Workspace-User'), id);
      if (call.body) assert.equal(new Headers(call.headers).get('Content-Type'), 'application/json');
      assert.equal(call.mode, 'same-origin');
      assert.equal(call.credentials, 'same-origin');
      assert.equal(call.cache, 'no-store');
      assert.equal(call.redirect, 'error');
    }
  });
  return { lib, calls, queue, events };
}

async function opened(t, kb = a) {
  const f = fixture(t);
  f.queue.push(list(a, b), kb === a ? docs(first, second) : grantedDocs(kb.member_id, other));
  assert.equal(await f.lib.refresh(), true);
  assert.equal(await f.lib.select(kb.kb_id), true);
  assert.deepEqual(f.events.splice(0), ['reset']);
  return f;
}

function assertHidden(lib) {
  assert.equal(lib.blocked, true);
  assert.equal(lib.current, null);
  assert.equal(lib.scope, undefined);
  assert.deepEqual(lib.documents, []);
  assert.deepEqual(lib.members, []);
  assert.equal(lib.selected, undefined);
}

test('restoring a saved scope publishes documents and selection together, never widening empty scope', async t => {
  const {lib,queue} = await opened(t);
  const pending = Promise.withResolvers();
  const controller = new AbortController();
  queue.push(list(a,b),pending.promise);
  const read = lib.restore({kb_id:'b',document_ids:[]},controller.signal,{},b.member_id);
  await tick();
  assert.equal(lib.current.kb_id,'a');
  controller.abort();
  pending.resolve(grantedDocs(b.member_id,other));
  assert.equal(await read,false);
  assert.equal(lib.current.kb_id,'a');
  queue.push(list(a,b),grantedDocs(b.member_id,other));
  assert.equal(await lib.restore({kb_id:'b',document_ids:[]},new AbortController().signal,{},b.member_id),true);
  assert.deepEqual(lib.scope,{kb_id:'b',document_ids:[]});
  queue.push(list(a,b),docs(second));
  assert.equal(await lib.restore({kb_id:'a',document_ids:['d1']},new AbortController().signal,{d1:'v1'},null),false);
  assert.deepEqual(lib.scope,{kb_id:'b',document_ids:[]});
  queue.push(list(a,b),docs(first,second));
  assert.equal(await lib.restore({kb_id:'a'},new AbortController().signal,{d1:'v1'},null),'expanded');
  assert.deepEqual(lib.scope,{kb_id:'a',document_ids:['d1']});
});

test('refresh stays personal until explicit selection, even with one library and zero documents', async t => {
  const { lib, calls, queue, events } = fixture(t);
  assert.ok(isReactive(lib));
  assert.equal(lib.busy, false);
  assert.equal(calls.length, 0);
  queue.push(list(a), docs());
  assert.equal(await lib.refresh(), true);
  assert.deepEqual(lib.libraries, [a]);
  assert.equal(lib.blocked, false);
  assert.equal(lib.current, null);
  assert.equal(lib.scope, undefined);
  assert.deepEqual(events, []);
  assert.equal(await lib.select('a'), true);
  assert.deepEqual(lib.current, a);
  assert.deepEqual(lib.scope, { kb_id: 'a' });
  lib.choose([]);
  assert.deepEqual(lib.scope, { kb_id: 'a', document_ids: [] });
  lib.leave();
  assert.equal(lib.blocked, false);
  assert.equal(lib.scope, undefined);
  assert.deepEqual(events, ['reset', 'reset', 'reset']);
  assert.deepEqual(calls.map(c => [c.method, c.url]), [['GET', base], ['GET', base + '/a/documents']]);
});

test('selection snapshots never expand to all on removal or when new documents arrive', async t => {
  const { lib, events, queue } = await opened(t);
  const ids = ['d1'];
  lib.choose(ids);
  ids.push('d2');
  lib.scope.document_ids.push('d2');
  assert.deepEqual(lib.selected, ['d1']);
  lib.choose(['d1']);
  assert.deepEqual(events, ['reset']);
  queue.push(list(a), docs(second), list(a), docs(second, first));
  assert.equal(await lib.refresh(), true);
  assert.deepEqual(lib.scope, { kb_id: 'a', document_ids: [] });
  assert.equal(await lib.refresh(), true);
  assert.deepEqual(lib.selected, []);
  lib.choose();
  assert.deepEqual(lib.scope, { kb_id: 'a' });
});

test('refresh compares versions by ID and preserves a newer choice during the request', async t => {
  const { lib, events, queue } = await opened(t);
  const pending = Promise.withResolvers();
  queue.push(list(a), pending.promise, list(a), docs({ ...first, version_id: 'updated' }, second));
  const checking = lib.refresh();
  await tick();
  lib.choose(['d1']);
  pending.resolve(docs(second, first));
  assert.equal(await checking, true);
  assert.deepEqual(lib.selected, ['d1']);
  assert.deepEqual(events.splice(0), ['reset']);
  assert.equal(await lib.refresh(), true);
  assert.deepEqual(lib.selected, ['d1']);
  assert.deepEqual(events, ['reset']);
});

test('only a change to the selected versions resets a scoped conversation', async t => {
  const { lib, events, queue } = await opened(t);
  lib.choose(['d1']);
  events.length = 0;
  queue.push(list(a), docs(first, second, other), list(a), docs(first, { ...second, version_id:'new' }),
    list(a), docs(second), list(a), docs(first, second));
  for (let i = 0; i < 2; i++) {
    assert.ok(await lib.refresh());
    assert.deepEqual(lib.selected, ['d1']);
    assert.deepEqual(events, []);
  }
  assert.ok(await lib.refresh());
  assert.deepEqual(lib.selected, []);
  assert.deepEqual(events.splice(0), ['reset']);
  assert.ok(await lib.refresh());
  assert.deepEqual(events, []);
  lib.choose();
  events.length = 0;
  queue.push(list(a), docs(first, second, other));
  assert.ok(await lib.refresh());
  assert.deepEqual(events, ['reset']);
});

test('role change resets chat but a new grant even with the same role requires explicit reselection', async t => {
  const { lib, events, queue, calls } = await opened(t, b);
  const editor = { ...b, role: 'editor' };
  const regrant = { ...editor, member_id: bob.member_id };
  lib.choose([]);
  queue.push(list(editor), grantedDocs(editor.member_id, other), list(regrant), list(regrant),
    grantedDocs(regrant.member_id, other));
  assert.equal(await lib.refresh(), true);
  assert.deepEqual(lib.current, editor);
  assert.deepEqual(lib.scope, { kb_id: 'b', document_ids: [] });
  assert.deepEqual(events.splice(0), ['reset', 'reset']);
  assert.equal(await lib.refresh(), false);
  assertHidden(lib);
  assert.equal(calls.at(-1).url, base);
  assert.deepEqual(events, ['reset']);
  assert.equal(await lib.refresh(), true);
  assertHidden(lib);
  assert.equal(await lib.select('b'), true);
  assert.deepEqual(lib.current, regrant);
  assert.deepEqual(lib.scope, { kb_id: 'b' });
});

for (const action of ['open', 'refresh']) {
  test(`${action} rejects regrant between list and documents even with identical versions`, async t => {
    const { lib, events, queue, calls } = await opened(t, action === 'open' ? a : b);
    const rejoined = { ...b, member_id: bob.member_id };
    if (action === 'open') {
      queue.push(people(owner, bob));
      assert.equal(await lib.loadMembers(), true);
    } else queue.push(list(a, b));
    lib.choose([]);
    events.length = 0;
    const pending = Promise.withResolvers();
    queue.push(pending.promise);
    const checking = action === 'open' ? lib.select('b') : lib.refresh();
    await tick();
    assert.equal(calls.at(-1).url, base + '/b/documents');
    pending.resolve(grantedDocs(rejoined.member_id, other));
    assert.equal(await checking, false);
    assertHidden(lib);
    assert.deepEqual(lib.libraries, [a]);
    assert.deepEqual(events, ['reset']);
    assert.equal(lib.busy, false);
    assert.ok(lib.error);
    queue.push(list(a, rejoined), grantedDocs(rejoined.member_id, other));
    assert.equal(await lib.refresh(), true);
    assertHidden(lib);
    assert.equal(await lib.select('b'), true);
    assert.deepEqual(lib.current, rejoined);
    assert.deepEqual(lib.scope, { kb_id: 'b' });
  });
}

for (const [label, kb, response] of [
  ['member missing ID', b, docs()], ['member null ID', b, grantedDocs(null)],
  ['owner with grant', a, grantedDocs(b.member_id)], ['owner with null ID', a, grantedDocs(null)],
]) {
  test(`even an empty document response must identify the listed grant: ${label}`, async t => {
    const { lib, queue, events } = await opened(t, kb);
    queue.push(list(kb), response);
    assert.equal(await lib.refresh(), false);
    assertHidden(lib);
    assert.deepEqual(events, ['reset']);
  });
}

test('creation cannot publish a non-owner directory after an owner receipt', async t => {
  const { lib, queue, events } = fixture(t);
  queue.push(Response.json(a, { status: 201 }), grantedDocs(b.member_id, first));
  assert.equal(await lib.create(a.name), false);
  assertHidden(lib);
  assert.deepEqual(events, ['reset']);
  assert.equal(lib.busy, false);
});

test('a stale list body parsed after regrant cannot reinstate the old scope or fetch its documents', async t => {
  const { lib, events, queue, calls } = await opened(t, b);
  const rejoined = { ...b, member_id: bob.member_id };
  const body = new TransformStream();
  const writer = body.writable.getWriter();
  queue.push(new Response(body.readable), list(rejoined));
  const stale = lib.refresh();
  await writer.write(new TextEncoder().encode(JSON.stringify({ libraries: [b] })));
  assert.equal(await lib.refresh(), false);
  assertHidden(lib);
  await writer.close();
  assert.equal(await stale, false);
  assertHidden(lib);
  assert.deepEqual(lib.libraries, [rejoined]);
  assert.deepEqual(events, ['reset']);
  assert.equal(calls.length, 4);
});

test('a role change followed by a failed document check clears the old chat once', async t => {
  const { lib, events, queue } = await opened(t, b);
  const pending = Promise.withResolvers();
  queue.push(list({ ...b, role: 'editor' }), pending.promise);
  const checking = lib.refresh();
  await tick();
  assert.deepEqual(events, ['reset']);
  pending.resolve(failure(503));
  assert.equal(await checking, false);
  assertHidden(lib);
  assert.deepEqual(events, ['reset']);
});

test('list and documents each have a 15s deadline; timing out the directory blocks the scope', async t => {
  const { lib, events, queue, calls } = await opened(t, b);
  const deadlines = [];
  t.mock.method(AbortSignal, 'timeout', ms => {
    const controller = new AbortController();
    deadlines.push({ ms, controller });
    return controller.signal;
  });
  const pending = Promise.withResolvers();
  queue.push(list(b), pending.promise);
  const checking = lib.refresh();
  await tick();
  assert.deepEqual(deadlines.map(d => d.ms), [15000, 15000]);
  const signal = calls.at(-1).signal;
  signal.addEventListener('abort', () => pending.reject(signal.reason), { once: true });
  deadlines[0].controller.abort();
  assert.equal(signal.aborted, false);
  deadlines[1].controller.abort(new DOMException('deadline', 'TimeoutError'));
  assert.equal(signal.aborted, true);
  assert.equal(await checking, false);
  assertHidden(lib);
  assert.equal(lib.busy, false);
  assert.match(lib.error, /无法确认/);
  assert.deepEqual(events, ['reset']);
});

test('a timeout during member receipt parsing cannot turn a late JSON body into success', async t => {
  const { lib, queue, events, calls } = await opened(t);
  queue.push(people(owner, bob));
  await lib.loadMembers();
  const deadline = new AbortController();
  t.mock.method(AbortSignal, 'timeout', () => deadline.signal);
  const body = new TransformStream();
  const writer = body.writable.getWriter();
  queue.push(new Response(body.readable));
  const saving = lib.saveMember('bob', 'editor', grant);
  await writer.write(new TextEncoder().encode(JSON.stringify({ ...bob, role: 'editor' })));
  deadline.abort(new DOMException('deadline', 'TimeoutError'));
  await writer.close();
  assert.equal(await saving, false);
  assert.equal(calls.at(-1).signal.aborted, true);
  assert.match(lib.memberError, /未确认/);
  assert.equal(lib.busy, false);
  assert.deepEqual(lib.members, []);
  assert.deepEqual(events, []);
});

for (const [label, result] of [['late documents', docs(first)], ['late 401', failure(401)]]) {
  test(`switch immediately hides old content and ignores ${label} even if fetch ignores abort`, async t => {
    const { lib, queue, calls, events } = await opened(t);
    const old = Promise.withResolvers(), next = Promise.withResolvers();
    queue.push(list(a, b), old.promise, next.promise);
    const checking = lib.refresh();
    await tick();
    const switching = lib.select('b');
    assert.ok(calls.at(-2).signal.aborted);
    assert.deepEqual(lib.documents, []);
    assert.equal(lib.scope, undefined);
    assert.equal(lib.blocked, true);
    assert.deepEqual(events, ['reset']);
    old.resolve(result);
    assert.equal(await checking, false);
    assert.equal(lib.busy, true);
    next.resolve(grantedDocs(b.member_id, other));
    assert.equal(await switching, true);
    assert.equal(lib.busy, false);
    assert.deepEqual(lib.documents, [other]);
    assert.deepEqual(lib.scope, { kb_id: 'b' });
    assert.deepEqual(events, ['reset']);
  });
}

for (const [label, responses] of [
  ['removed grant', [list(b)]], ['denied list', [failure(403)]], ['invisible library', [list(a), failure(404)]],
  ['availability unknown', [failure(503)]], ['broken JSON', [list(a), new Response('{')]],
  ['unknown role', [list({ ...a, role: 'admin' })]], ['duplicate library', [list(a, a)]],
  ['missing grant', [list(a, { ...b, member_id: undefined })]], ['owner grant', [list({ ...a, member_id: b.member_id })]],
  ['local namespace', [list(a, { ...b, kb_id: 'local' })]], ['duplicate document', [list(a), docs(first, first)]],
  ['invalid version', [list(a), docs({ ...first, version_id: ' ' })]],
  ['invalid count', [list(a), docs({ ...first, chunk_count: 0 })]],
]) {
  test(`failed recheck hides restricted data and background refresh stays blocked: ${label}`, async t => {
    const { lib, queue, events } = await opened(t);
    queue.push(people(owner, bob), ...responses, list(a), docs(first));
    await lib.loadMembers();
    assert.equal(await lib.refresh(), false);
    assertHidden(lib);
    assert.ok(lib.error && !lib.error.includes('PRIVATE'));
    assert.deepEqual(events, ['reset']);
    assert.equal(await lib.refresh(), true);
    assertHidden(lib);
    assert.equal(await lib.select('a'), true);
    assert.equal(lib.blocked, false);
    assert.equal(lib.error, '');
  });
}

for (const action of ['revoke', 'leave', 'dispose']) {
  test(`${action} invalidates both a pending list and a late member response`, async t => {
    const { lib, queue, events, calls } = await opened(t);
    const members = Promise.withResolvers(), listing = Promise.withResolvers();
    queue.push(members.promise, listing.promise);
    const loading = lib.loadMembers(), checking = lib.refresh();
    lib[action]();
    assert.ok(calls.slice(-2).every(c => c.signal.aborted));
    assert.equal(lib.busy, false);
    members.resolve(people(owner, bob));
    listing.resolve(failure(401));
    assert.deepEqual(await Promise.all([loading, checking]), [false, false]);
    assert.deepEqual(lib.members, []);
    assert.equal(lib.current, null);
    assert.equal(lib.blocked, action !== 'leave');
    assert.ok(!events.includes('invalid'));
    if (action === 'dispose') {
      assert.equal(await lib.refresh(), false);
      assert.deepEqual(lib.libraries, []);
      assert.equal(calls.length, 4);
    } else assert.deepEqual(events, ['reset']);
  });
}

test('an invalid identity cannot issue a request, and a mismatched reply never signs out the user', async t => {
  const { lib, queue, calls, events } = fixture(t);
  const anonymous = useLibraries('  ', () => assert.fail(), () => {});
  assert.equal(await anonymous.refresh(), false);
  assert.equal(calls.length, 0);
  queue.push(Response.json({ libraries: [a] }, { headers: { 'X-Workspace-User': 'another' } }));
  assert.equal(await lib.refresh(), false);
  assert.deepEqual(lib.libraries, []);
  assert.deepEqual(events, []);
});

for (const action of ['refresh', 'select', 'create', 'loadMembers', 'saveMember', 'removeMember']) {
  test(`current 401 from ${action} closes the workspace once and prevents further requests`, async t => {
    const { lib, queue, events, calls } = await opened(t);
    queue.push(people(owner, bob), failure(401));
    assert.equal(await lib.loadMembers(), true);
    const args = { select: ['b'], create: ['新库'], saveMember: ['bob', 'editor', grant],
      removeMember: [bob.member_id] };
    assert.equal(await lib[action](...(args[action] ?? [])), false);
    assertHidden(lib);
    assert.deepEqual(lib.libraries, []);
    assert.equal(events.filter(e => e === 'invalid').length, 1);
    assert.equal(await lib.refresh(), false);
    assert.equal(calls.length, 4);
  });
}

test('mixed, duplicated or null selections cannot silently become all documents', async t => {
  const { lib } = await opened(t);
  for (const invalid of [['d1', 'd3'], ['d2', 'd2'], null, Array(1)]) {
    lib.choose(invalid);
    assert.equal(lib.blocked, true);
    assert.equal(lib.scope, undefined);
    lib.choose([]);
    assert.deepEqual(lib.scope, { kb_id: 'a', document_ids: [] });
  }
});

test('create validates the name, uses the confirmed new ID and checks its published directory', async t => {
  const { lib, calls, queue, events } = fixture(t);
  queue.push(Response.json(a, { status: 201 }), docs());
  for (const invalid of ['  ', 'a'.repeat(81), 'a\nb']) assert.equal(await lib.create(invalid), false);
  assert.equal(calls.length, 0);
  assert.equal(await lib.create('  手记  '), true);
  assert.deepEqual(calls.map(c => [c.url, c.method, c.body]), [
    [base, 'POST', { name: '手记' }], [base + '/a/documents', 'GET', undefined],
  ]);
  assert.deepEqual(lib.libraries, [a]);
  assert.deepEqual(lib.current, a);
  assert.deepEqual(events, ['reset']);
});

for (const [label, response] of [
  ['unavailable', failure(503)], ['unexpected status', Response.json(a)],
  ['wrong role', Response.json(b, { status: 201 })], ['wrong name', Response.json({ ...a, name: '其他' }, { status: 201 })],
]) {
  test(`unconfirmed creation (${label}) needs a list refresh before retry`, async t => {
    const { lib, queue, events, calls } = fixture(t);
    queue.push(response, list(a));
    assert.equal(await lib.create(a.name), false);
    assert.match(lib.error, /未确认/);
    assert.equal(await lib.create(a.name), false);
    assert.equal(calls.length, 1);
    assert.equal(await lib.refresh(), true);
    assert.deepEqual(lib.libraries, [a]);
    assert.equal(lib.current, null);
    assert.deepEqual(events, []);
  });
}

test('owner adds, changes, and removes the exact grant with validated receipts', async t => {
  const { lib, calls, queue, events } = await opened(t);
  const editor = { ...bob, role: 'editor' };
  const path = base + '/a/members';
  queue.push(people(owner), Response.json(bob), Response.json(editor), new Response(null, { status: 204 }));
  assert.equal(await lib.loadMembers(), true);
  assert.equal(await lib.saveMember(' Bob ', 'viewer', { account_id: `  ${account.account_id}  ` }), true);
  assert.deepEqual(lib.members, [owner, bob]);
  assert.equal(await lib.saveMember('bob', 'editor', grant), true);
  assert.deepEqual(lib.members, [owner, editor]);
  assert.equal(await lib.removeMember(bob.member_id), true);
  assert.deepEqual(lib.members, [owner]);
  assert.deepEqual(calls.slice(2).map(c => [c.method, c.url, c.body]), [
    ['GET', path, undefined], ['PUT', path, { username: 'bob', ...account, role: 'viewer' }],
    ['PUT', path, editor], ['DELETE', path + '/' + bob.member_id, undefined],
  ]);
  assert.deepEqual(events, []);
});

test('non-owners cannot fetch or mutate membership', async t => {
  const { lib, calls, events } = await opened(t, b);
  assert.equal(await lib.loadMembers(), false);
  assert.equal(await lib.saveMember('bob', 'viewer', account), false);
  assert.equal(await lib.removeMember(bob.member_id), false);
  assert.equal(calls.length, 2);
  assert.deepEqual(events, []);
});

test('rejects a second owner role, missing or mismatched grant, and non-ASCII aliases before writing', async t => {
  const { lib, calls, queue } = await opened(t);
  queue.push(people(owner, bob));
  assert.equal(await lib.loadMembers(), true);
  assert.equal(await lib.saveMember('alice', 'viewer', account), false);
  assert.equal(await lib.saveMember('alice', 'viewer', {member_id:null}), false);
  assert.equal(await lib.saveMember('kelvin', 'owner', account), false);
  assert.equal(await lib.saveMember('\u212Aelvin', 'editor', account), false);
  assert.equal(await lib.saveMember('Bob', 'editor', account), false);
  assert.equal(await lib.saveMember('eve', 'viewer', grant), false);
  assert.equal(await lib.removeMember(null), false);
  assert.equal(calls.length, 3);
  assert.deepEqual(lib.members, [owner, bob]);
});

const invalidTargets = [undefined, null, {}, { account_id:'   ' }, { account_id:null },
  { ...account, member_id:null }, { ...account, ...grant }];

test('HTTP service fails closed before sending an ambiguous or username-only PUT', async t => {
  const { calls, queue } = fixture(t);
  const api = libraryApi('alice-id');
  const { signal } = new AbortController();
  queue.push(Response.json(bob));
  for (const target of invalidTargets) {
    await assert.rejects(api.save('a', 'bob', 'viewer', target, signal), LibraryError);
  }
  assert.equal(calls.length, 0);
});

test('no username-only fallback, empty identifier, or mixed add and role change', async t => {
  const { lib, calls, queue } = await opened(t);
  queue.push(people(owner, bob), Response.json({...bob, username:'eve', member_id:'grant-eve'}));
  await lib.loadMembers();
  for (const target of invalidTargets) {
    assert.equal(await lib.saveMember('eve', 'viewer', target), false);
  }
  assert.equal(await lib.saveMember('bob', 'editor', { ...grant, ...account }), false);
  assert.equal(calls.length, 3);
  assert.deepEqual(lib.members, [owner, bob]);
});

test('422 permits correction without leaking details, 403 immediately removes private data', async t => {
  const { lib, calls, queue, events } = await opened(t);
  queue.push(people(owner), failure(422), failure(403));
  await lib.loadMembers();
  assert.equal(await lib.saveMember('bob', 'viewer', account), false);
  assert.match(lib.memberError, /账号编号/);
  assert.doesNotMatch(lib.memberError, /PRIVATE|未确认/);
  assert.deepEqual(lib.members, [owner]);
  assert.equal(await lib.saveMember('bob', 'viewer', account), false);
  assertHidden(lib);
  assert.deepEqual(events, ['reset']);
  assert.deepEqual(calls.slice(3).map(c => c.method), ['PUT', 'PUT']);
});

test('an add receipt for a different login or reused grant never publishes a member', async t => {
  const { lib, queue } = await opened(t);
  for (const receipt of [{...bob, username:'eve'}, {...bob, role:'editor'}, {...bob, member_id:'other-grant'}]) {
    queue.push(people(owner, {...bob, username:'chen', member_id:'other-grant'}), Response.json(receipt));
    await lib.loadMembers();
    assert.equal(await lib.saveMember('bob', 'viewer', account), false);
    assert.deepEqual(lib.members, []);
    assert.equal(lib.addUnconfirmed, true);
  }
});

test('409 on add refreshes without turning a duplicate into an edit or a success', async t => {
  const { lib, calls, queue } = await opened(t);
  queue.push(people(owner), failure(409), people(owner, bob));
  await lib.loadMembers();
  assert.equal(await lib.saveMember('bob', 'editor', account), false);
  assert.match(lib.memberError, /冲突/);
  assert.equal(await lib.saveMember('bob', 'editor', account), false);
  assert.deepEqual(lib.members, [owner, bob]);
  assert.deepEqual(calls.slice(3).map(c => c.method), ['PUT', 'GET']);
});

test('409 refreshes members without replaying removal and permits an explicit retry', async t => {
  const { lib, queue, calls } = await opened(t);
  queue.push(people(owner, bob), failure(409), people(owner, bob), new Response(null, { status: 204 }));
  await lib.loadMembers();
  assert.equal(await lib.removeMember(bob.member_id), false);
  assert.match(lib.memberError, /重试/);
  assert.deepEqual(lib.members, [owner, bob]);
  assert.deepEqual(calls.slice(3).map(c => c.method), ['DELETE', 'GET']);
  assert.equal(await lib.removeMember(bob.member_id), true);
  assert.equal(lib.memberError, '');
});

test('stale role update refreshes the grant and cannot act on a replacement by username', async t => {
  const { lib, queue, calls } = await opened(t);
  const rejoined = { ...bob, member_id: b.member_id };
  queue.push(people(owner, bob), failure(409), people(owner, rejoined));
  await lib.loadMembers();
  assert.equal(await lib.saveMember('bob', 'editor', grant), false);
  assert.deepEqual(lib.members, [owner, rejoined]);
  assert.equal(await lib.saveMember('bob', 'editor', grant), false);
  assert.equal(await lib.removeMember(bob.member_id), false);
  assert.equal(calls.length, 5);
});

test('404 for a mismatched login or ID is indistinguishable from an unknown account', async t => {
  const { lib, queue, events, calls } = await opened(t);
  queue.push(people(owner));
  await lib.loadMembers();
  for (const [name, id] of [['ghost',account.account_id], ['bob2',account.account_id],
    ['bob',account.account_id.slice(0,8)], ['bob',account.account_id.toLowerCase()]]) {
    queue.push(failure(404), people(owner));
    assert.equal(await lib.saveMember(name, 'viewer', {account_id:id}), false);
    assert.equal(lib.memberError, '登录名与账号编号不匹配。');
    assert.deepEqual(calls.at(-2).body, {username:name, account_id:id, role:'viewer'});
    assert.deepEqual(lib.members, [owner]);
  }
  assert.deepEqual(lib.current, a);
  assert.deepEqual(events, []);
  queue.push(failure(404), failure(403));
  assert.equal(await lib.saveMember('bob', 'viewer', account), false);
  assertHidden(lib);
  assert.deepEqual(events, ['reset']);
});

test('a lost add receipt blocks writes through a failed read and never retries on a matching name', async t => {
  const { lib, calls, queue } = await opened(t);
  queue.push(people(owner), failure(503), failure(503), people(owner, bob));
  await lib.loadMembers();
  assert.equal(await lib.saveMember('bob', 'viewer', account), false);
  assert.deepEqual(lib.members, []);
  assert.match(lib.memberError, /添加结果未确认/);
  assert.equal(await lib.loadMembers(), false);
  assert.match(lib.memberError, /添加结果未确认/);
  assert.equal(await lib.saveMember('bob', 'viewer', account), false);
  assert.equal(await lib.loadMembers(), true);
  assert.deepEqual(lib.members, [owner, bob]);
  assert.equal(lib.memberError, '');
  assert.deepEqual(calls.slice(3).map(c => c.method), ['PUT', 'GET', 'GET']);
});

test('an add submitted before leaving cannot restore the roster in a different library', async t => {
  const { lib, calls, queue } = await opened(t);
  const pending = Promise.withResolvers();
  queue.push(people(owner), pending.promise, grantedDocs(b.member_id));
  await lib.loadMembers();
  const adding = lib.saveMember('bob', 'viewer', account);
  assert.equal(calls.at(-1).method, 'PUT');
  assert.equal(await lib.select('b'), true);
  pending.resolve(Response.json(bob));
  assert.equal(await adding, false);
  assert.deepEqual(lib.members, []);
  assert.equal(lib.memberError, '');
  assert.deepEqual(lib.current, b);
});

test('an inaccessible 409 readback takes precedence over the retry notice', async t => {
  const { lib, queue, events } = await opened(t);
  queue.push(people(owner, bob), failure(409), failure(401));
  await lib.loadMembers();
  assert.equal(await lib.removeMember(bob.member_id), false);
  assertHidden(lib);
  assert.ok(events.includes('invalid'));
  assert.equal(lib.memberError, '');
});

test('unknown or mismatched member receipts cannot claim success or be blindly resubmitted', async t => {
  const { lib, queue, calls, events } = await opened(t);
  for (const response of [failure(503), Response.json(bob), Response.json({ ...bob, role: 'editor', member_id: b.member_id }),
    Response.json({ ...bob, role: 'editor', username: 'eve' })]) {
    queue.push(people(owner, bob), response);
    assert.equal(await lib.loadMembers(), true);
    assert.equal(await lib.saveMember('bob', 'editor', grant), false);
    assert.match(lib.memberError, /未确认/);
    const count = calls.length;
    assert.equal(await lib.saveMember('bob', 'editor', grant), false);
    assert.equal(calls.length, count);
    assert.deepEqual(lib.members, []);
  }
  assert.deepEqual(events, []);
});

test('cancelled creation may already be committed and requires a fresh list before another POST', async t => {
  const { lib, calls, queue, events } = fixture(t);
  const pending = Promise.withResolvers();
  queue.push(pending.promise, list(a));
  const creating = lib.create(a.name);
  lib.leave();
  pending.resolve(Response.json(a, { status: 201 }));
  assert.equal(await creating, false);
  assert.deepEqual(lib.libraries, []);
  assert.equal(await lib.create(a.name), false);
  assert.equal(calls.length, 1);
  assert.match(lib.error, /未确认/);
  assert.equal(await lib.refresh(), true);
  assert.deepEqual(lib.libraries, [a]);
  assert.equal(lib.current, null);
  assert.deepEqual(events, []);
});

test('confirmed creation followed by a lost directory is not a failed POST or a reason to create twice', async t => {
  const { lib, calls, queue } = fixture(t);
  queue.push(Response.json(a, { status: 201 }), failure(503), list(a), docs());
  assert.equal(await lib.create(a.name), false);
  assert.match(lib.error, /已创建/);
  assertHidden(lib);
  assert.equal(await lib.create(a.name), false);
  assert.equal(calls.length, 2);
  assert.equal(await lib.refresh(), true);
  assert.equal(await lib.select('a'), true);
  assert.deepEqual(lib.scope, { kb_id: 'a' });
});

test('a late 409 readback cannot restore a previous owner view or sign out a new selection', async t => {
  const { lib, calls, events, queue } = await opened(t);
  const pending = Promise.withResolvers();
  queue.push(people(owner, bob), failure(409), pending.promise, grantedDocs(b.member_id, other));
  await lib.loadMembers();
  const removing = lib.removeMember(bob.member_id);
  await tick();
  assert.equal(calls.at(-1).method, 'GET');
  assert.equal(await lib.select('b'), true);
  pending.resolve(failure(401));
  assert.equal(await removing, false);
  assert.deepEqual(lib.current, b);
  assert.equal(lib.memberError, '');
  assert.deepEqual(lib.members, []);
  assert.deepEqual(events, ['reset']);
});

test('a second write cannot overtake the first, and a background catalog check does not cancel it', async t => {
  const { lib, calls, queue } = await opened(t);
  const pending = Promise.withResolvers();
  queue.push(people(owner, bob), pending.promise, list(a), docs(first, second));
  await lib.loadMembers();
  const removing = lib.removeMember(bob.member_id);
  assert.equal(await lib.saveMember('bob', 'editor', grant), false);
  assert.equal(await lib.loadMembers(), false);
  assert.equal(await lib.refresh(), true);
  assert.equal(lib.busy, true);
  assert.equal(calls[3].signal.aborted, false);
  pending.resolve(new Response(null, { status: 204 }));
  assert.equal(await removing, true);
  assert.equal(lib.busy, false);
  assert.deepEqual(lib.members, [owner]);
});

test('invalid member lists and a 200 DELETE hide unconfirmed grants, while 404 on read removes access', async t => {
  const { lib, events, queue } = await opened(t);
  for (const response of [people(bob), people(owner, owner), people(owner, { ...bob, member_id: null }),
    people(owner, { ...bob, role: 'admin' }), people(owner, bob, { ...bob, member_id: b.member_id })]) {
    queue.push(response);
    assert.equal(await lib.loadMembers(), false);
    assert.deepEqual(lib.members, []);
    assert.ok(lib.memberError);
  }
  queue.push(people(owner, bob), Response.json({ success: true }), failure(404));
  assert.equal(await lib.loadMembers(), true);
  assert.equal(await lib.removeMember(bob.member_id), false);
  assert.match(lib.memberError, /未确认/);
  assert.deepEqual(events, []);
  assert.equal(await lib.loadMembers(), false);
  assertHidden(lib);
  assert.deepEqual(events, ['reset']);
});

test('explicitly selecting every document remains a snapshot and cannot exceed 500 IDs', async t => {
  const { lib, queue } = fixture(t);
  const many = Array.from({ length: 501 }, (_, i) => ({
    document_id: `d${i}`, version_id: `v${i}`, filename: `${i}.pdf`, chunk_count: 1,
  }));
  const ids = many.map(doc => doc.document_id);
  queue.push(list(a), docs(...many.slice(0, 500)), list(a), docs(...many));
  await lib.refresh();
  await lib.select('a');
  lib.choose(ids.slice(0, 500));
  assert.equal(await lib.refresh(), true);
  assert.deepEqual(lib.scope.document_ids, ids.slice(0, 500));
  lib.choose(ids);
  assert.equal(lib.blocked, true);
  assert.equal(lib.scope, undefined);
});
