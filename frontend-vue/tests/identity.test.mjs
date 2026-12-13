import assert from 'node:assert/strict';
import test from 'node:test';
import { createIdentity } from '../src/composables/useIdentity.ts';

const profile = { id: 'alice-id', username: 'alice', role: 'user' };
const ok = value => Response.json(value);
const failure = status => new Response(null, {status});

function fixture(t) {
  const pending = new Map(), queue = [], requests = [];
  const storage = {
    setItem: (name, value) => pending.set(name, value),
    getItem: name => pending.get(name) ?? null,
    removeItem: name => pending.delete(name),
  };
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    requests.push({url, init});
    assert.ok(queue.length, `Unexpected request ${url}`);
    return queue.shift();
  });
  return {storage, pending, queue, requests, auth: createIdentity(storage)};
}

test('only an explicit local response opens the single-user workspace', async t => {
  const {auth, queue, requests} = fixture(t);
  for (const response of [failure(404), failure(503), ok({}), ok({mode:'guess'}), new Response('bad')]) {
    queue.push(response);
    await auth.start();
    assert.equal(auth.phase.value, 'unavailable');
  }
  queue.push(ok({mode:'local'}));
  await auth.start();
  assert.equal(auth.phase.value, 'local');
  assert.ok(requests.every(r => r.url === '/api/v1/auth/mode'));
});

test('a late profile cannot reopen the workspace after invalidation', async t => {
  const {auth, queue} = fixture(t);
  const delayed = Promise.withResolvers();
  queue.push(ok({mode:'account'}), delayed.promise);
  const loading = auth.start();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(queue.length, 0);
  assert.equal(auth.phase.value, 'checking');
  auth.invalidate();
  delayed.resolve(ok(profile));
  await loading;
  assert.equal(auth.phase.value, 'login');
  assert.equal(auth.user.value, null);
});

test('logout locks before I/O, persists across reload and requires a 204', async t => {
  const {auth, queue, requests, storage, pending} = fixture(t);
  queue.push(ok({mode:'account'}), ok(profile), failure(503));
  await auth.start();
  assert.equal(auth.phase.value, 'private');
  const leaving = auth.logout();
  assert.equal(auth.user.value, null);
  await leaving;
  assert.equal(auth.phase.value, 'locked');
  assert.equal(requests.at(-1).init.headers['X-Workspace-User'], profile.id);
  const reload = createIdentity(storage);
  await reload.start();
  assert.equal(reload.phase.value, 'locked');
  assert.equal(requests.length, 3);
  queue.push(ok({}), failure(204));
  await reload.retry();
  assert.equal(reload.phase.value, 'locked');
  await reload.retry();
  assert.equal(reload.phase.value, 'login');
  assert.equal(pending.size, 0);
});

test('bad credentials, concurrent login and account changes never reuse a profile', async t => {
  const {auth, queue, pending} = fixture(t);
  queue.push(ok({mode:'account'}), failure(401), failure(401), failure(409), ok(profile));
  await auth.start();
  await auth.login('alice', 'synthetic');
  assert.equal(auth.phase.value, 'login');
  assert.match(auth.error.value, /账号或密码/);
  await auth.login('alice', 'synthetic');
  assert.equal(auth.user.value.id, profile.id);
  queue.push(ok({...profile, id:'other'}));
  await auth.verify();
  assert.equal(auth.user.value, null);
  assert.equal(auth.phase.value, 'login');
  assert.equal(pending.size, 0);
});

test('login requires a confirmed profile and idle expiry closes the page', async t => {
  const {auth, queue, requests} = fixture(t);
  queue.push(ok({mode:'account'}), failure(401), ok(profile), ok(profile), failure(401));
  await auth.start();
  await auth.login('alice', 'synthetic');
  assert.equal(auth.phase.value, 'private');
  assert.equal(requests.at(-1).url, '/api/v1/auth/me');
  await auth.verify();
  assert.equal(auth.phase.value, 'login');
  assert.match(auth.notice.value, /过期/);
});

test('a concurrent sign-in for a different account cannot silently select it', async t => {
  const {auth, queue} = fixture(t);
  queue.push(ok({mode:'account'}), failure(401), failure(409), ok(profile));
  await auth.start();
  await auth.login('bob','synthetic');
  assert.equal(auth.user.value, null);
  assert.match(auth.notice.value, /其他账号/);
});

for (const same of [true, false]) {
  test(`mask during delayed focus check and resume only same identity (${same})`, async t => {
    const {auth, queue} = fixture(t);
    const wait = Promise.withResolvers();
    queue.push(ok({mode:'account'}), ok(profile), wait.promise, ok(same ? profile : {...profile,id:'bob-id'}));
    await auth.start();
    const recheck = auth.verify(true);
    assert.equal(auth.phase.value, 'checking');
    wait.resolve(failure(503));
    await recheck;
    assert.equal(auth.phase.value, 'unavailable');
    assert.equal(auth.user.value.id, profile.id);
    await auth.retry();
    assert.equal(auth.phase.value, same ? 'private' : 'login');
    assert.equal(auth.user.value?.id, same ? profile.id : undefined);
  });
}
