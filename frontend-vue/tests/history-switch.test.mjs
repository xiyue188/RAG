import assert from 'node:assert/strict';
import {after, test} from 'node:test';
import {fileURLToPath} from 'node:url';
import {ref, nextTick} from 'vue';
import {createServer} from 'vite';

const root = fileURLToPath(new URL('../',import.meta.url));
const vite = await createServer({root, configFile:false, envFile:false, resolve:{alias:{'@':root+'src'}},
  server:{middlewareMode:true, watch:null, hmr:false, ws:false}, optimizeDeps:{noDiscovery:true}});
after(() => vite.close());
const {useChatHistory} = await vite.ssrLoadModule('/src/composables/useChatHistory.ts');

function setup(t) {
  const chat = {currentSessionId:ref('A'), messages:ref([]), lastAnswer:ref(), isThinking:ref(false)};
  const clear = t.mock.fn();
  const history = useChatHistory('user',chat,{},t.mock.fn(),clear);
  const calls = t.mock.method(globalThis,'fetch',async url => url.endsWith('/chat/sessions')
    ? Response.json({sessions:[], next_cursor:null})
    : Response.json({detail:'conversation_unavailable'}, {status:404}));
  return {chat,history,clear,calls};
}

test('an active turn cannot be replaced by a stale partial conversation', async t => {
  const {chat,history,clear,calls} = setup(t);
  chat.isThinking.value = true;
  assert.equal(await history.open('A'),false);
  assert.equal(calls.mock.callCount(),0);
  assert.equal(clear.mock.callCount(),0);
});

test('opening an unavailable B preserves the draft and answer in A', async t => {
  const {history,clear} = setup(t);
  assert.equal(await history.open('B'),false);
  assert.equal(clear.mock.callCount(),0);
  assert.match(history.error.value,/不可用/);
});

test('a revoked current replay clears the answer and draft immediately', async t => {
  const {chat,history,clear} = setup(t);
  chat.messages.value.push({content:'Q'}, {content:'answer',traceId:'one',status:'complete'});
  await history.evidence(chat.messages.value[1]);
  await nextTick();
  assert.equal(clear.mock.callCount(),1);
});
