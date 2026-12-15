import assert from 'node:assert/strict';
import test from 'node:test';
import { effectScope, nextTick, reactive } from 'vue';
import { useSourceReader } from '../src/composables/useSourceReader.ts';
import { libraryApi, LibraryError } from '../src/services/libraries.ts';

const book = { document_id:'d1', version_id:'v1', filename:'讲义.pdf', chunk_count:4 };
const notes = { document_id:'d2', version_id:'v2', filename:'手记.md', chunk_count:1 };
const replay = { number:3, chunkId:'v1_chunk_2', file:book.filename, category:'课件', content:'',
  locator:{ document_id:'d1', version_id:'v1', chunk_id:'v1_chunk_2', seq:2, char_start:2, char_end:8 } };
const stream = { number:7, chunkId:'v2_chunk_0', file:notes.filename, category:'笔记', content:'实时原句' };
const preview = (doc, texts, truncated = false) => Response.json({
  document_id:doc.document_id, version_id:doc.version_id, filename:doc.filename, truncated,
  sections:texts.map((text, i) => ({ location:`第 ${i+1} ${doc === book ? '页' : '段'}`, text })),
});
const range = (change = {}) => ({ document_id:'d1', version_id:'v1', filename:book.filename,
  char_start:2, char_end:8, truncated:false, sections:[{location:'原文片段', text:'甲乙\n\n丙丁'}], ...change });
const pages = () => Response.json(range());
const denied = status => Response.json({detail:'受限诊断'}, {status});
const settle = () => new Promise(resolve => setImmediate(resolve));

function open(t, citations, ...responses) {
  const events = [], requests = [];
  t.mock.method(globalThis, 'fetch', (url, init) => {
    requests.push({ url, ...init });
    return responses.shift();
  });
  const props = reactive({ ownerId:'alice', citations, illustrated:true, lib:{
    current:{ kb_id:'kb', name:'课程', role:'viewer', member_id:'grant' },
    documents:[{...book}, {...notes}], blocked:false, busy:false,
  }});
  const scope = effectScope();
  const reader = scope.run(() => useSourceReader(props, name => events.push(name)));
  t.after(() => scope.stop());
  return { ...reader, props, events, requests, scope };
}

test('reads only the expanded range with account and grant, switching to plain preview for SSE', async t => {
  const { state, rows, props, requests } = open(t, [replay, stream], pages(), preview(notes,['实时原句']));
  await settle();
  assert.equal(state.value.text, '甲乙\n\n丙丁');
  assert.deepEqual(rows.value.map(r => r.number), [3,7]);
  assert.equal(requests.length, 1);
  assert.equal(requests[0].url, '/api/v1/libraries/kb/documents/d1/versions/v1/preview?char_start=2&char_end=8');
  assert.equal(requests[0].headers['X-Workspace-User'], 'alice');
  assert.equal(requests[0].headers['X-Library-Member'], 'grant');
  assert.equal(requests[0].cache, 'no-store');
  props.illustrated = false;
  await nextTick();
  assert.equal(requests.length, 1);
  props.selected = 7;
  await nextTick();
  assert.equal(state.value.status, 'loading');
  assert.ok(!state.value.text);
  await settle();
  assert.equal(state.value.text, '实时原句');
  assert.equal(requests[1].url, '/api/v1/libraries/kb/documents/d2/versions/v2/preview');
});

test('locator-less SSE needs a unique excerpt in the authorized version', async t => {
  const slow = Promise.withResolvers();
  const { state, props, requests } = open(t, [stream], slow.promise,
    preview(notes,['其他正文']), preview(notes,['实时原句','实时原句']), preview(notes,['实时原句'],true));
  assert.equal(state.value.status, 'loading');
  assert.ok(!state.value.text);
  slow.resolve(preview(notes,['前文实时原句后文']));
  await settle();
  assert.equal(state.value.text, '实时原句');
  for (const id of [2,3,4]) {
    props.citations = [{...stream, number:id}];
    await settle();
    assert.equal(state.value.status, 'missing');
    assert.ok(!state.value.text);
  }
  for (const change of [{content:''}, {chunkId:'v2_chunk_0x'}, {chunkId:'v2_chunk_1'},
    {chunkId:'old_chunk_0'}, {chunkId:'v2_chunk_00'}, {file:'同名手记.md'}]) {
    props.citations = [{...stream, ...change}];
    await settle();
    assert.ok(!state.value.text);
  }
  assert.equal(requests.length, 4);
});

test('malformed locators cannot fall through to SSE matching', async t => {
  const { props, state, requests } = open(t, []);
  for (const change of [{version_id:'new'}, {document_id:'d2'}, {chunk_id:'other'}, {seq:1},
    {char_start:-1}, {char_end:2}, {char_end:3.5}, {char_end:100}]) {
    props.citations = [{...replay, content:'甲乙\n\n丙丁', locator:{...replay.locator,...change}}];
    await settle();
    assert.equal(state.value.status, 'missing');
    assert.ok(!state.value.text);
  }
  assert.equal(requests.length, 0);
});

test('a short preview, conflicting quote or wrong version never yields a partial excerpt', async t => {
  const { state, props } = open(t, [replay], preview(book,['开头被截'], true), pages(),
    preview({...book,version_id:'new'},['错误版本的受限正文']));
  await settle();
  assert.equal(state.value.status, 'error');
  props.citations = [{...replay, content:'另外\n\n内容'}];
  await settle();
  assert.equal(state.value.status, 'missing');
  props.citations = [replay];
  await settle();
  assert.equal(state.value.status, 'error');
  assert.ok(!state.value.text);
});

test('switch, clear and unmount cancel the pending read, including late permission errors', async t => {
  const first = Promise.withResolvers(), second = Promise.withResolvers(), third = Promise.withResolvers();
  const { props, requests, events, state, rows, scope } = open(t, [replay, stream], first.promise,
    preview(notes,['实时原句']), second.promise, third.promise);
  assert.equal(requests.length, 1);
  props.selected = 7;
  await settle();
  assert.equal(requests[0].signal.aborted, true);
  first.resolve(pages());
  await settle();
  assert.equal(state.value.text, '实时原句');
  props.selected = 3;
  await nextTick();
  props.citations = [];
  await nextTick();
  assert.deepEqual(rows.value, []);
  assert.ok(!state.value.text);
  second.resolve(denied(401));
  props.citations = [replay];
  await nextTick();
  scope.stop();
  third.resolve(denied(403));
  await settle();
  assert.equal(requests.length, 4);
  assert.ok(requests.every(r => r.signal.aborted));
  assert.deepEqual(events, []);
});

for (const status of [401,403,404,409]) {
  test(`HTTP ${status} clears all titles and text and reports the current failure once`, async t => {
    const { props, state, rows, events } = open(t, [replay, stream], pages(), denied(status));
    await settle();
    props.selected = 7;
    await settle();
    assert.deepEqual(events, [status === 401 ? 'invalid' : 'revoked']);
    assert.deepEqual(rows.value, []);
    assert.ok(!state.value.text);
  });
}

test('regrant cannot inherit the old answer or accept a late response', async t => {
  const slow = Promise.withResolvers();
  const { props, requests, events, state, rows } = open(t, [replay], slow.promise);
  props.lib.current.member_id = 'new-member';
  await nextTick();
  slow.resolve(pages());
  await settle();
  assert.equal(requests.length, 1);
  assert.equal(requests[0].signal.aborted, true);
  assert.deepEqual(rows.value, []);
  assert.ok(!state.value.text);
  assert.deepEqual(events, []);
});

test('missing history content cannot be reconstructed from a sequence number or document name', async t => {
  const { requests, state } = open(t, [{ ...stream, content:'' }]);
  await settle();
  assert.equal(state.value.status, 'missing');
  assert.equal(requests.length, 0);
});

test('a distant Markdown range is returned verbatim, including whitespace and non-BMP characters', async t => {
  const locator = { document_id:'d2', version_id:'v2', chunk_id:'v2_chunk_0', seq:0, char_start:15002, char_end:15006 };
  const { state, requests } = open(t, [{...stream, locator, content:''}], Response.json({
    ...notes, char_start:15002, char_end:15006, truncated:false, sections:[{location:'原文片段', text:' \u{20000}甲\n'}],
  }));
  await settle();
  assert.match(requests[0].url, /preview\?char_start=15002&char_end=15006$/);
  assert.equal(state.value.text, ' \u{20000}甲\n');
});

test('range API checks both coordinates, truncation, one section and code point length', async t => {
  const api = libraryApi('alice');
  const read = range => api.preview({kb_id:'kb',role:'owner'},book,new AbortController().signal,range);
  const exact = {char_start:2,char_end:8};
  const parts = [{location:'A',text:'甲乙丙'}, {location:'B',text:'丁戊己'}];
  const invalid = [{char_start:1}, {char_end:9}, {char_start:undefined}, {char_end:undefined},
    {truncated:true}, {sections:[]}, {sections:parts}, {sections:[{location:'A',text:'\u{20000}甲乙丙丁'}]}];
  const responses = [...invalid, {}].map(change => range(change));
  const fetch = t.mock.method(globalThis,'fetch', () => Response.json(responses.shift()));
  for (const change of [{char_start:-1}, {char_end:2}, {char_end:5.1}, {char_start:undefined}]) {
    await assert.rejects(read({...exact,...change}), LibraryError);
  }
  assert.equal(fetch.mock.callCount(), 0);
  for (const change of invalid) await assert.rejects(read(exact), LibraryError, JSON.stringify(change));
  assert.deepEqual(await read(exact),range());
});

test('ordinary polling keeps the same selected excerpt through directory refresh and rechecks new coordinates', async t => {
  const { props, state, requests, rows } = open(t, [replay], pages(), Response.json(range({
    char_start:10,char_end:12,sections:[{location:'片段',text:'新句'}],
  })));
  await settle();
  const lib = props.lib;
  lib.polling = lib.busy = true;
  await nextTick();
  assert.equal(state.value.text, '甲乙\n\n丙丁');
  lib.current = {...lib.current};
  lib.documents = lib.documents.map(d => ({...d}));
  props.citations = [{...replay, locator:{...replay.locator}}];
  await nextTick();
  assert.equal(rows.value.length,1);
  assert.equal(state.value.text, '甲乙\n\n丙丁');
  lib.busy = lib.polling = false;
  await settle();
  assert.equal(requests.length,1);
  props.citations[0].locator.char_start = 10;
  props.citations[0].locator.char_end = 12;
  await nextTick();
  assert.equal(state.value.status,'loading');
  await settle();
  assert.equal(state.value.text,'新句');
  assert.equal(requests.length,2);
  lib.polling = lib.busy = true;
  lib.documents[0].version_id = 'new';
  await nextTick();
  assert.ok(!state.value.text);
  assert.deepEqual(rows.value,[]);
});

test('polling preserves an in-flight request but changing the SSE chunk still requires a read', async t => {
  const slow = Promise.withResolvers();
  const citation = {...stream, chunkId:'v1_chunk_0', file:book.filename};
  const { props, state, requests } = open(t,[citation],slow.promise,preview(book,['其他正文']));
  props.lib.polling = props.lib.busy = true;
  props.lib.documents = [{...book}];
  await nextTick();
  assert.equal(requests.length,1);
  assert.equal(requests[0].signal.aborted,false);
  slow.resolve(preview(book,['实时原句']));
  await settle();
  assert.equal(state.value.text,'实时原句');
  props.citations = [{...citation, chunkId:'v1_chunk_1'}];
  await settle();
  assert.equal(requests.length,2);
  assert.equal(state.value.status,'missing');
});

test('a late selection change cannot reopen a denied answer', async t => {
  const { props, events, rows, state, requests } = open(t, [replay,stream], denied(404), preview(notes,['实时原句']));
  await settle();
  props.selected = 7;
  await settle();
  assert.deepEqual(events, ['revoked']);
  assert.equal(requests.length, 1);
  assert.deepEqual(rows.value, []);
  assert.ok(!state.value.text);
});

test('permission recheck hides text and titles until the new read succeeds', async t => {
  const slow = Promise.withResolvers();
  const { props, rows, state } = open(t, [replay], pages(), slow.promise);
  await settle();
  assert.ok(state.value.text);
  props.lib.busy = true;
  await nextTick();
  assert.deepEqual(rows.value, []);
  assert.ok(!state.value.text);
  props.lib.busy = false;
  await nextTick();
  assert.equal(state.value.status, 'loading');
  slow.resolve(pages());
  await settle();
  assert.equal(state.value.text, '甲乙\n\n丙丁');
});

test('retry rechecks authorization and does not expose the service error or cached text', async t => {
  const { state, retry, events } = open(t, [replay], denied(503), pages());
  await settle();
  assert.equal(state.value.status, 'error');
  assert.doesNotMatch(JSON.stringify(state.value), /受限诊断/);
  retry();
  await settle();
  assert.equal(state.value.text, '甲乙\n\n丙丁');
  assert.deepEqual(events, []);
});

for (const [name, change] of [
  ['empty scope', lib => lib.selected = []], ['outside subset', lib => lib.selected = ['d2']],
  ['same-name replacement', lib => lib.documents[0].version_id = 'new'],
  ['blocked', lib => lib.blocked = true], ['personal', lib => lib.current = null],
]) {
  test(`${name} hides the previous excerpt and filename without another request`, async t => {
    const { props, requests, state, rows } = open(t, [replay], pages());
    await settle();
    assert.ok(state.value.text);
    change(props.lib);
    await nextTick();
    assert.ok(!state.value.text);
    assert.deepEqual(rows.value, []);
    assert.equal(requests.length, 1);
  });
}
