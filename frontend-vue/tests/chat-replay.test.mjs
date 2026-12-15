import assert from 'node:assert/strict';
import test from 'node:test';
import { readReplay, listSessions } from '../src/services/chatReplay.ts';
import { markOccurrences } from '../src/utils/occurrences.ts';

const answer = '编号[1]，\u{20bb7}的解释[1]。再引[1]';
const offsets = [answer.indexOf('[1]', 6), answer.lastIndexOf('[1]')];
const occurrences = offsets.map(answer_offset => ({ number:1, chunk_id:'c', answer_offset }));
const turn = { traceId:'trace', question:'原问', content:answer };
const replay = {
  session_id:'s', trace_id:'trace', status:'ok', query:turn.question, answer,
  replay_source:'persisted', replay_status:'complete', context_evidence:{
    schema_version:1, candidate:[{chunk_id:'c', file:'甲', rank:1, used_in_answer:true, relevance:0}],
    context:{chunk_ids:['c']}, cited:{chunk_ids:['c']}, citation_occurrences:occurrences,
    citations:[{chunk_id:'c',number:1,file:'甲',category:'论文', relevance:0}],
    source:'documents', source_policy:'strict', support_verification:{status:'not_performed'},
  },
};
const signal = new AbortController().signal;
function serve(t, body, status = 200) {
  return t.mock.method(globalThis, 'fetch', async (_url, init) => {
    assert.equal(init.headers['X-Workspace-User'], 'u');
    assert.equal(init.cache, 'no-store');
    assert.equal(init.method,'GET');
    return Response.json(body, {status});
  });
}

test('replace only saved UTF-16 offsets, retaining other identical numbers', () => {
  assert.equal(markOccurrences(answer, occurrences, n => `@${n}`), '编号[1]，\u{20bb7}的解释@1。再引@1');
});
test('only a saved exact answer may supply citations, including a zero relevance', async t => {
  const fetch = serve(t,replay);
  const result = await readReplay('u','s',turn,signal);
  assert.equal(result.policy,'strict');
  assert.equal(result.citationDetails[0].relevance,0);
  assert.equal(result.evidence.citation_occurrences.length,2);
  assert.equal(fetch.mock.calls[0].arguments[0],'/api/v1/runs/trace/replay');
  for (const change of [{question:'乙'},{traceId:'other'},{content:answer+'?'}]) {
    await assert.rejects(readReplay('u','s',{...turn,...change},signal));
  }
  await assert.rejects(readReplay('u','other',turn,signal));
});
test('invalid marker or mismatched evidence never creates a link', async t => {
  const body = structuredClone(replay);
  serve(t,body);
  body.context_evidence.citation_occurrences[0].answer_offset--;
  await assert.rejects(readReplay('u','s',turn,signal));
  body.context_evidence.citation_occurrences = occurrences;
  body.context_evidence.context.chunk_ids = [];
  await assert.rejects(readReplay('u','s',turn,signal));
});
for (const replay_status of ['corrupt','not_recorded']) {
  test(`${replay_status} is not a successful empty retrieval`, async t => {
    serve(t,{...replay,replay_status,context_evidence:null});
    assert.deepEqual(await readReplay('u','s',turn,signal),{replayStatus:replay_status});
  });
}
test('an empty authorized page can still have a next cursor', async t => {
  const fetch = serve(t,{sessions:[], next_cursor:'next'});
  assert.equal((await listSessions('u',signal,'a=b')).next_cursor,'next');
  assert.equal(fetch.mock.calls[0].arguments[0],'/api/v1/chat/sessions?cursor=a%3Db');
});
test('withdrawn permission and a failed query are not empty results', async t => {
  serve(t,{},404);
  await assert.rejects(readReplay('u','s',turn,signal), {status:404});
  await assert.rejects(listSessions('u',signal),{status:404});
});
