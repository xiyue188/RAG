import assert from 'node:assert/strict';
import test from 'node:test';
import { useLibraries } from '../src/composables/useLibraries.ts';

const base = '/api/v1/libraries';
const editor = { kb_id:'a', role:'editor', member_id:'m1', name:'甲' };
const viewer = { ...editor, role:'viewer' };
const owner = { kb_id:'b', role:'owner', name:'乙' };
const doc = { document_id:'d1', version_id:'v1', filename:'讲义.md', chunk_count:1 };
const next = { ...doc, version_id:'v2' };
const extra = { ...doc, document_id:'d2', version_id:'v3', filename:'追加.txt' };
const preview = { document_id:'d1', version_id:'v1', filename:doc.filename, truncated:true,
  sections:[{ location:'第 2 段', text:'<img>\n末段' }] };
const file = (name = doc.filename) => new File(['text'], name);
const task = { task_id:'t1', operation_id:'de650bb8-9ef1-43ee-9c4c-022b02092a16', filename:doc.filename,
  size_bytes:4, document_id:'d1', expected_version:'v1', status:'pending', version_id:null,
  retry_of:null, error:null, created_at:'2026-12-15T00:01:00Z', chunk_count:null };
const done = { ...task, status:'done', version_id:'v2', chunk_count:1 };
const failed = { ...task, status:'error', error:'需要文字层' };
const list = (kb = editor) => Response.json({ libraries:[kb,owner] });
const directory = (...documents) => Response.json({ member_id:'m1', documents });
const jobs = (...tasks) => Response.json({ tasks });
const error = status => Response.json({ detail:'PRIVATE' }, { status });
const limited = seconds => new Response(null, { status:429, headers:{ 'Retry-After':String(seconds) } });
const tick = () => new Promise(resolve => setImmediate(resolve));

async function opened(t, kb = editor) {
  const calls = [], events = [], unexpected = [];
  const replies = [list(kb === owner ? editor : kb), kb === owner ? Response.json({documents:[]}) : directory(doc)];
  t.mock.method(globalThis,'fetch',async (url, init) => {
    calls.push({ url, ...init });
    if (!replies.length) unexpected.push(url);
    const reply = replies.shift();
    return typeof reply === 'function' ? reply(init.body, url) : reply;
  });
  const lib = useLibraries('alice', () => events.push('invalid'), () => events.push('reset'));
  t.after(() => {
    lib.dispose();
    assert.deepEqual(unexpected, []);
    for (const {url, headers, body, cache, credentials} of calls) {
      const h = new Headers(headers);
      assert.equal(h.get('X-Workspace-User'), 'alice');
      assert.equal(cache, 'no-store');
      assert.equal(credentials, 'same-origin');
      if (/\/uploads|\/tasks|\/preview/.test(url)) {
        assert.equal(h.get('X-Library-Member'), url.startsWith(`${base}/a/`) ? 'm1' : null);
        if (body) assert.equal(h.has('Content-Type'), false, 'browser supplies multipart boundary');
      }
    }
  });
  assert.ok(await lib.refresh());
  assert.ok(await lib.select(kb.kb_id));
  calls.length = events.length = 0;
  assert.ok(lib.files, 'The account library needs a grant-scoped document controller');
  return {lib, files:lib.files, calls, events, replies};
}

test('viewer preview is version-bound and refuses malformed sections, other versions and writer calls', async t => {
  const { files, calls, replies } = await opened(t, viewer);
  await files.loadTasks();
  await files.submit([{file:file(), target:doc}]);
  assert.equal(calls.length, 0);
  replies.push(Response.json(preview));
  await files.read(doc);
  assert.equal(calls[0].url, `${base}/a/documents/d1/versions/v1/preview`);
  assert.deepEqual(files.preview, preview);
  for (const change of [{version_id:'v2'}, {document_id:'d2'}, {filename:'other'}, {sections:[{text:'secret'}]}]) {
    replies.push(Response.json({...preview,...change}));
    await files.read(doc);
    assert.equal(files.preview, null);
    assert.ok(files.previewError);
  }
});

test('editor retries only an explicit failure with a new operation and an unchanged replacement target', async t => {
  const {files, calls, replies, lib} = await opened(t);
  replies.push(jobs(failed));
  await files.loadTasks();
  assert.equal(calls[0].url, `${base}/a/tasks`);
  await files.submit([{file:file('changed.txt')}], failed);
  await files.submit([{file:file()}]);
  await files.submit([{file:file(), target:next}], failed);
  await files.submit([{file:file('new.txt')}, {file:file('new.txt')}]);
  assert.equal(calls.length, 1);
  const pending = Promise.withResolvers();
  replies.push(pending.promise);
  const retry = files.submit([{file:file(),target:doc}], failed);
  await files.submit([{file:file(),target:doc}], failed);
  assert.equal(calls.length, 2);
  const {url, body, method} = calls[1];
  assert.equal(method, 'POST');
  assert.equal(url, `${base}/a/uploads`);
  assert.ok(body instanceof FormData);
  assert.equal(await body.get('file').text(), 'text');
  const operation_id = body.get('operation_id');
  assert.match(operation_id, /^[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}$/i);
  assert.notEqual(operation_id, task.operation_id);
  assert.deepEqual([body.get('retry_of'),body.get('document_id'),body.get('expected_version')], ['t1','d1','v1']);
  pending.resolve(Response.json({...task,task_id:'t2',operation_id,retry_of:'t1'}, {status:202}));
  await retry;
  assert.deepEqual(files.tasks.map(row => row.status), ['pending','error']);
  assert.deepEqual(lib.documents, [doc]);
  assert.equal(lib.busy, false);
});

test('a lost owner receipt is recoverable only by operation; an empty lookup never resubmits', async t => {
  const {files,calls,replies} = await opened(t,owner);
  replies.push(() => { throw new TypeError('offline'); });
  await files.submit([{file:file()}]);
  const body = calls[0].body;
  assert.deepEqual([...body.keys()].sort(), ['file','operation_id']);
  const operation_id = body.get('operation_id');
  assert.equal(files.tasks[0].status, 'unknown');
  replies.push(jobs(),jobs({...task,expected_version:null,document_id:null,operation_id}));
  await files.check(files.tasks[0]);
  assert.equal(files.tasks[0].status, 'unknown');
  await files.submit([{file:file()}]);
  await files.check(files.tasks[0]);
  assert.equal(files.tasks[0].status,'pending');
  assert.deepEqual(calls.map(c => c.method), ['POST','GET','GET']);
  assert.equal(calls[1].url, `${base}/b/tasks?operation_id=${operation_id}`);
});

test('a mixed batch keeps a per-file rejection and distrusts a mismatched 202', async t => {
  const {files,replies,calls} = await opened(t, owner);
  replies.push(error(413), Response.json(done,{status:202}));
  await files.submit([{file:file('big.pdf')},{file:file()}]);
  assert.equal(calls.length,2);
  assert.notEqual(calls[0].body.get('operation_id'),calls[1].body.get('operation_id'));
  assert.equal(files.tasks.find(row => row.filename === 'big.pdf').status,'rejected');
  assert.equal(files.tasks.find(row => row.filename === doc.filename).status,'unknown');
  assert.doesNotMatch(JSON.stringify(files.tasks),/PRIVATE/);
});

test('publication during focus review queues a fresh directory and never expands explicit selection', async t => {
  const {files, lib, replies, calls, events} = await opened(t);
  lib.choose(['d1']);
  events.length = 0;
  const slow = Promise.withResolvers();
  replies.push(Response.json(preview),jobs(task),list(),slow.promise,Response.json(done),list(),directory(next,extra));
  await files.read(doc);
  await files.loadTasks();
  const focus = lib.refresh();
  await tick();
  await files.check(files.tasks[0]);
  assert.equal(calls[4].url,`${base}/a/tasks/t1`);
  assert.equal(calls[3].signal.aborted,false);
  slow.resolve(directory(doc));
  assert.ok(await focus);
  await tick();
  assert.deepEqual(lib.documents,[next,extra]);
  assert.deepEqual(lib.scope,{kb_id:'a',document_ids:['d1']});
  assert.equal(files.preview,null);
  assert.deepEqual(events,['reset']);
  replies.push(jobs(task));
  await files.loadTasks();
  assert.equal(files.tasks[0].status,'done');
});

test('switching stops the remaining batch, preview and task reads, including late 401s', async t => {
  const {files,lib,calls,events,replies} = await opened(t);
  const slow = Promise.withResolvers();
  replies.push(slow.promise,slow.promise,slow.promise,Response.json({documents:[doc]}));
  const work = [files.read(doc),files.loadTasks(),files.submit([{file:file('one.md')},{file:file('two.txt')}])];
  assert.ok(await lib.select('b'));
  slow.resolve(error(401));
  await Promise.all(work);
  assert.ok(calls.slice(0,3).every(call => call.signal.aborted));
  assert.equal(calls.length,4);
  assert.deepEqual(events,['reset']);
  assert.deepEqual(lib.current,owner);
  assert.deepEqual(files.tasks,[]);
  assert.equal(files.preview,null);
});

test('downgrade clears private tasks immediately and regrant blocks the old preview', async t => {
  const {files,lib,calls,replies} = await opened(t);
  const slow = Promise.withResolvers();
  replies.push(jobs(task),slow.promise,list(viewer),directory(doc),Response.json(preview),list({...editor,member_id:'m2'}));
  await files.loadTasks();
  const checking = files.check(files.tasks[0]);
  await lib.refresh();
  slow.resolve(Response.json(done));
  await checking;
  assert.ok(calls[1].signal.aborted);
  assert.deepEqual(files.tasks,[]);
  await files.read(doc);
  assert.ok(files.preview);
  await lib.refresh();
  assert.equal(files.preview,null);
  assert.equal(lib.blocked,true);
});

test('preview 404 checks current access; expired task session invalidates the workspace', async t => {
  const {files,lib,replies,events} = await opened(t);
  replies.push(error(404),list(),directory(doc),error(401));
  await files.read(doc);
  await tick();
  assert.ok(files.previewError);
  assert.deepEqual(lib.current,editor);
  await files.loadTasks();
  assert.deepEqual(events,['invalid']);
  assert.equal(lib.current,null);
});

test('running stage follows the receipt through upload, list and detail, and clears on terminal failure', async t => {
  const {files,replies} = await opened(t);
  let running;
  replies.push(form => {
    running = {...task,operation_id:form.get('operation_id'),status:'running'};
    return Response.json({...running,stage:'parsing'},{status:202});
  });
  await files.submit([{file:file(),target:doc}]);
  assert.equal(files.tasks[0].stage,'parsing');
  replies.push(jobs({...running,stage:'chunking'}));
  await files.loadTasks();
  assert.equal(files.tasks[0].stage,'chunking');
  for (const stage of ['embedding','storing',null,undefined]) {
    replies.push(Response.json({...running,stage}));
    await files.check(files.tasks[0]);
    assert.equal(files.tasks[0].stage ?? null,stage ?? null);
  }
  replies.push(Response.json({...failed,operation_id:running.operation_id,stage:'embedding'}));
  await files.check(files.tasks[0]);
  assert.equal(files.tasks[0].status,'error');
  assert.equal(files.tasks[0].stage ?? null,null);
});

test('long-running tasks leave room for both directory checks under the default 30 requests per minute', async t => {
  t.mock.timers.enable({ apis:['setTimeout', 'Date'] });
  const {lib,files,calls,replies} = await opened(t);
  const running = {...task,status:'running',stage:'embedding'};
  // Opening the library already used two requests in the same window.
  replies.push(jobs(task), ...Array(40).fill((_,url) => {
    if (calls.length + 2 > 30) return limited(60);
    if (url === base) return list();
    if (url === `${base}/a/documents`) return directory(doc);
    if (url === `${base}/a/tasks/t1`) return Response.json(running);
    return error(404);
  }));
  await files.loadTasks();
  for (let ms = 500; ms < 60000; ms += 500) {
    t.mock.timers.tick(500);
    await tick();
    if (ms === 25000 || ms === 55000) assert.ok(await lib.refresh(), `directory blocked at ${ms} ms`);
  }
  assert.ok(calls.length + 2 < 30);
  assert.equal(files.tasks[0].stage,'embedding');
  assert.equal(files.taskError,'');
});

test('a throttled task waits for Retry-After across manual refresh and resumes only once', async t => {
  t.mock.timers.enable({ apis:['setTimeout', 'Date'] });
  const {files,calls,replies} = await opened(t);
  replies.push(jobs(task),limited(37),Response.json(failed));
  await files.loadTasks();
  await files.check(files.tasks[0]);
  assert.ok(files.taskError);
  t.mock.timers.tick(36999);
  await tick();
  await files.loadTasks();
  assert.equal(calls.length,2);
  t.mock.timers.tick(1);
  await tick();
  assert.equal(files.tasks[0].status,'error');
  assert.equal(files.taskError,'');
  t.mock.timers.tick(60000);
  assert.equal(calls.length,3);
});

test('an upload rejected by the rate limiter allows an explicit same-name replacement without replay', async t => {
  t.mock.timers.enable({ apis:['setTimeout', 'Date'] });
  const {files,calls,replies} = await opened(t);
  const item = {file:file(),target:doc};
  replies.push(limited(60), form => Response.json({...task,operation_id:form.get('operation_id')},{status:202}));
  await files.submit([item]);
  assert.equal(files.tasks[0].status,'rejected');
  assert.ok(files.tasks[0].error);
  t.mock.timers.tick(60000);
  await tick();
  assert.equal(calls.length,1);
  assert.equal(files.issue(item),'');
  await files.submit([item]);
  assert.deepEqual(calls.map(c => c.method),['POST','POST']);
  assert.notEqual(calls[1].body.get('operation_id'),calls[0].body.get('operation_id'));
  assert.equal(calls[1].body.get('expected_version'),'v1');
  assert.deepEqual(files.tasks.map(j => j.status),['pending','rejected']);
});

test('an accepted replacement publishes while the next upload is still sending', async t => {
  t.mock.timers.enable({ apis:['setTimeout', 'Date'] });
  const {lib,files,calls,replies} = await opened(t);
  const slow = Promise.withResolvers();
  replies.push(form => Response.json({...task,operation_id:form.get('operation_id')},{status:202}),
    jobs(),slow.promise,() => Response.json({...done,operation_id:calls[0].body.get('operation_id')}),list(),directory(next));
  const batch = files.submit([{file:file(),target:doc},{file:file(extra.filename)}]);
  await files.loadTasks(); // Opening the tasks tab can read an empty list before the first POST commits.
  await tick();
  assert.deepEqual(files.tasks.map(j => j.status),['pending','sending']);
  t.mock.timers.tick(10000);
  await tick();
  assert.equal(files.sending,true);
  assert.deepEqual(files.tasks.map(j => j.status),['done','sending']);
  assert.equal(calls[3].url,`${base}/a/tasks/t1`);
  assert.deepEqual(lib.documents,[next]);
  slow.resolve(error(413));
  await batch;
  t.mock.timers.tick(60000);
  assert.deepEqual(files.tasks.map(j => j.status),['done','rejected']);
  assert.equal(calls.length,6);
});

for (const denied of ['tasks','upload']) {
  test(`${denied} 403 clears writer data, cancels concurrent work and keeps the same grant's viewer selection`, async t => {
    const {lib,files,calls,replies,events} = await opened(t);
    const slow = Promise.withResolvers();
    const review = Promise.withResolvers();
    lib.choose(['d1']);
    events.length = 0;
    replies.push(jobs(task),slow.promise,error(403),review.promise,directory(doc));
    await files.loadTasks();
    const upload = () => files.submit([{file:file('one.txt')},{file:file('two.txt')}]);
    const late = denied === 'tasks' ? upload() : files.loadTasks();
    await (denied === 'tasks' ? files.loadTasks() : upload());
    assert.ok(calls[1].signal.aborted);
    assert.deepEqual(files.tasks,[]);
    assert.equal(files.sending || files.checking,false);
    assert.equal(lib.blocked,false);
    assert.equal(calls[3].url,base);
    slow.resolve(denied === 'tasks' ? error(401) : jobs(done));
    await late;
    review.resolve(list(viewer));
    await tick();
    assert.deepEqual(lib.current,viewer);
    assert.deepEqual(lib.scope,{kb_id:'a',document_ids:['d1']});
    assert.deepEqual(files.tasks,[]);
    assert.deepEqual(events,['reset']);
    assert.equal(calls.length,5);
  });
}

test('a writer 403 followed by a different grant still blocks access', async t => {
  const {lib,files,calls,replies} = await opened(t);
  replies.push(error(403),list({...viewer,member_id:'m2'}));
  await files.loadTasks();
  await tick();
  assert.deepEqual(calls.map(c => c.url),[`${base}/a/tasks`,base]);
  assert.equal(lib.blocked,true);
  assert.equal(lib.current,null);
  assert.deepEqual(lib.documents,[]);
});
