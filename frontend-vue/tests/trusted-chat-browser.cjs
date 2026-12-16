// From frontend-vue: node tests/trusted-chat-browser.cjs [build]. Uses an existing Vite build.
'use strict';
const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const { once } = require('node:events');
const { existsSync, mkdirSync, mkdtempSync } = require('node:fs');
const { join, resolve } = require('node:path');
const { createInterface } = require('node:readline');
const { chromium } = require('playwright');

const root = resolve(__dirname, '../..');
const build = resolve(process.argv[2] || join(root, 'frontend-vue/dist'));
const python = process.env.TEST_PYTHON || join(root, 'venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
const chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const button = (scope, name) => scope.getByRole('button', {name, exact:true});
const input = page => page.getByLabel('问题', {exact:true});
const policy = page => page.locator('select[aria-label="回答策略"]');
const session = (page, turn) => page.locator('.rail .session').filter({hasText:turn.question});
const panel = page => page.locator('aside[aria-label="核对面板"]');
const historyPath = turn => `/api/v1/chat/history/${turn.id}`;
const replayPath = turn => `/api/v1/runs/${turn.trace}/replay`;
const pathOf = item => new URL(item.url()).pathname;
const issues = [];

async function withServer(run) {
  assert.ok(existsSync(join(build, 'index.html')), `Missing frontend build: ${build}`);
  const tmp = join(root, '.tmp');
  mkdirSync(tmp, {recursive:true});
  const folder = mkdtempSync(join(tmp, 'identity-e2e-'));
  const server = spawn(python, ['-u', 'tests/identity_browser_server.py', folder, '0', build, '--library'],
    {cwd:root, windowsHide:true, stdio:['pipe','pipe','inherit']});
  const closed = once(server, 'close');
  const lines = createInterface({input:server.stdout});
  try {
    for await (const line of lines) {
      if (!line.startsWith('LOCAL_READY ')) continue;
      const origin = line.split(' ')[1];
      assert.match(origin, /^http:\/\/127\.0\.0\.1:\d+$/);
      lines.close();
      server.stdout.resume();
      console.log('READY', origin, build);
      return await run(origin);
    }
    throw new Error('Browser fixture exited before LOCAL_READY');
  } finally {
    server.stdin.end();
    assert.equal((await closed)[0], 0, 'Browser fixture failed');
  }
}

async function login(browser, origin, username) {
  const page = await browser.newPage({viewport:{width:1440,height:900}, hasTouch:true,
    serviceWorkers:'block', reducedMotion:'reduce'});
  page.setDefaultTimeout(15000);
  page.on('pageerror', e => issues.push(e.message));
  page.on('console', m => {
    if (m.location().url === origin + '/api/v1/auth/me' && /401/.test(m.text())) return;
    if (['error','warning'].includes(m.type())) issues.push(m.text());
  });
  await page.route('**/*', route => {
    const url = new URL(route.request().url());
    if (url.origin === origin && !url.pathname.startsWith('/api/v1/documents')) return route.continue();
    issues.push(`Unexpected request: ${url.origin}${url.pathname}`);
    return route.abort();
  });
  await page.goto(origin);
  assert.equal(await page.title(), 'DeepBlue Brain');
  await page.fill('#username', username);
  await page.fill('#password', 'only synthetic password');
  await page.click('#submit');
  await page.locator('#workspace').waitFor();
  assert.equal(await page.locator('.account').textContent(), username);
  return page;
}

async function snapshot(page, name) {
  if (process.env.SHOTS) await page.screenshot({path:join(process.env.SHOTS, name+'.png'), animations:'disabled'});
  assert.equal(await page.locator('vite-error-overlay').count(), 0);
  const overflow = await page.evaluate(() => [...document.querySelectorAll(
    'html,main,.surface,.desk,.thread,.tools,aside[aria-label="核对面板"],blockquote')]
    .filter(el => el.clientWidth && el.scrollWidth > el.clientWidth + 1).map(el => el.className || el.tagName));
  assert.deepEqual(overflow, [], `Horizontal overflow: ${name}`);
}

async function openLibrary(page) {
  await button(page, '知识库管理').click();
  await page.locator('.kb').filter({hasText:'海洋科学'}).click();
  await page.locator('.catalogue').waitFor();
}

async function grant(alice, bob, origin) {
  const me = await (await bob.request.get(origin+'/api/v1/auth/me')).json();
  await openLibrary(alice);
  await button(alice, '成员').click();
  await button(alice, '添加成员').click();
  await alice.getByLabel('登录名', {exact:true}).fill('bob');
  await alice.getByLabel('账号编号', {exact:true}).fill(me.id);
  const [added] = await Promise.all([
    alice.waitForResponse(r => r.url().endsWith('/members') && r.request().method() === 'PUT'),
    button(alice, '核对并添加').click(),
  ]);
  assert.equal(added.status(), 200);
  const member = await added.json();
  assert.equal(member.role, 'viewer');
  await button(alice, '移除 bob').waitFor();
  const [directory] = await Promise.all([bob.waitForResponse('**/libraries/*/documents'), openLibrary(bob)]);
  const {documents, member_id} = await directory.json();
  assert.equal(member_id, member.member_id);
  const kb = pathOf(directory).split('/').at(-2);
  const doc = filename => documents.find(d => d.filename === filename);
  return {kb, member_id, carbon:doc('海洋碳汇.md'), vent:doc('深海热泉.md')};
}

async function checkAnswer(page, turn, index = 0) {
  await page.locator('.thread article').getByText(turn.question, {exact:true}).waitFor();
  const body = page.locator('.thread article .answer').nth(index);
  await body.scrollIntoViewIfNeeded();
  const marker = body.locator('.citation-marker');
  await marker.first().waitFor();
  assert.equal(await marker.count(), 1, 'Only the saved occurrence may become a link');
  assert.equal((await body.textContent()).trim(), turn.answer);
  const before = await marker.evaluate(el => {
    const range = document.createRange();
    range.selectNodeContents(el.closest('.answer'));
    range.setEndBefore(el);
    return range.toString();
  });
  assert.equal(before, turn.answer.slice(0, turn.offset), 'Wrong marker at a literal [1] or UTF-16 offset');
  return marker;
}

async function ask(page, question, kb, doc, strategy, previous) {
  await input(page).fill(question);
  const [response] = await Promise.all([page.waitForResponse('**/chat/stream'), input(page).press('Enter')]);
  assert.equal(response.status(), 200);
  const sent = response.request().postDataJSON();
  assert.equal(sent.question, question);
  assert.equal(sent.session_id, previous?.id);
  assert.equal(sent.kb_id, kb);
  assert.deepEqual(sent.document_ids, [doc.document_id]);
  assert.ok(sent.use_retrieval && sent.enable_citation);
  assert.equal(sent.source_policy ?? 'smart', strategy);
  const frames = (await response.text()).split(/\r?\n/).filter(line => line.startsWith('data: '))
    .map(line => JSON.parse(line.slice(6)));
  assert.equal(frames[0].type, 'connected');
  const {session_id:id, trace_id:trace} = frames[0].data;
  assert.match(id, /^\S+$/);
  assert.match(trace, /^\S+$/);
  if (previous) {
    assert.equal(id, previous.id);
    assert.notEqual(trace, previous.trace);
  }
  const last = frames.at(-1);
  assert.equal(last.type, 'done', `Unexpected terminal: ${last.data.code}`);
  assert.ok(last.data.success && last.data.trace_id === trace && last.data.source === 'documents');
  assert.equal(last.data.source_policy ?? 'smart', strategy);
  const answer = frames.filter(e => e.type === 'answer_chunk').map(e => e.data.content).join('');
  const citations = frames.find(e => e.type === 'citations').data.citations;
  const chunk = doc.version_id+'_chunk_0';
  assert.deepEqual(citations.map(c => [c.number,c.file,c.chunk_id]), [[1,doc.filename,chunk]]);
  const {content, locator, occurrences} = citations[0];
  assert.equal(locator.document_id, doc.document_id);
  assert.equal(locator.version_id, doc.version_id);
  assert.ok(content && answer.endsWith(content+'[1]'));
  const offset = answer.lastIndexOf('[1]');
  assert.deepEqual(occurrences.map(o => o.answer_offset), [offset]);
  if (strategy === 'strict') assert.match(answer, /样本\u{1d434}\[1\]：/u);
  const turn = {id, trace, question, answer, offset, chunk, locator, content, strategy, doc};
  await checkAnswer(page, turn, previous ? 1 : 0);
  return turn;
}

async function showSource(page, turn) {
  await (await checkAnswer(page, turn)).click();
  const quote = panel(page).locator('blockquote');
  await quote.filter({hasText:turn.content}).waitFor();
  assert.equal(await quote.count(), 1);
  assert.equal((await quote.textContent()).trim(), turn.content);
  assert.ok((await panel(page).innerText()).includes(turn.doc.filename));
}

async function analyze(page, turn) {
  await button(page, '分析').click();
  await panel(page).getByText('未执行', {exact:true}).waitFor();
  const fields = await panel(page).locator('dt').evaluateAll(rows => Object.fromEntries(
    rows.map(row => [row.textContent, row.nextElementSibling.textContent])));
  assert.deepEqual([fields['候选'], fields['进入上下文'], fields['被引'], fields['支持验证']], ['1','1','1','未执行']);
  assert.equal(fields['追踪 ID'], turn.trace);
  assert.equal(fields['回答策略'], turn.strategy === 'strict' ? '严格回答' : '智能回答');
}

async function reloadSessions(page, turns) {
  const [list] = await Promise.all([
    page.waitForResponse(r => pathOf(r) === '/api/v1/chat/sessions'), page.reload(),
  ]);
  assert.equal(list.status(), 200);
  const {sessions} = await list.json();
  for (const turn of turns) {
    assert.equal(sessions.find(row => row.session_id === turn.id)?.title, turn.question);
    await session(page, turn).waitFor();
  }
}

async function replay(page, library, turn) {
  await reloadSessions(page, [turn]);
  const {kb, member_id} = library;
  const {doc, chunk} = turn;
  const preview = `/api/v1/libraries/${kb}/documents/${doc.document_id}/versions/${doc.version_id}/preview`;
  const [history, saved] = await Promise.all([
    page.waitForResponse(r => pathOf(r) === historyPath(turn)),
    page.waitForResponse(r => pathOf(r) === replayPath(turn)),
    session(page, turn).click(),
  ]);
  const rows = await history.json();
  assert.deepEqual(rows.scope, {kb_id:kb, document_ids:[doc.document_id]});
  assert.deepEqual(rows.scope_versions, {[doc.document_id]:doc.version_id});
  assert.equal(rows.scope_member_id, member_id);
  assert.deepEqual(rows.history.map(row => row.content), [turn.question,turn.answer]);
  assert.equal(rows.history[1].metadata.trace_id, turn.trace);
  const data = await saved.json();
  assert.deepEqual([data.session_id,data.trace_id,data.query,data.answer], [turn.id,turn.trace,turn.question,turn.answer]);
  assert.deepEqual([data.replay_status,data.replay_source,data.status], ['complete','persisted','ok']);
  const evidence = data.context_evidence;
  assert.equal(evidence.source_policy, turn.strategy);
  assert.deepEqual(evidence.candidate.map(c => c.chunk_id), [chunk]);
  const {selection,shadow} = evidence.retrieval;
  assert.deepEqual(selection.pool.map(c => [c.chunk_id, c.reason]), [[chunk,'selected']]);
  assert.equal(selection.rerank_candidates, 0);
  assert.deepEqual([shadow.basis,shadow.classification,shadow.reason], ['cosine','uncertain','insufficient_scores']);
  assert.ok(!JSON.stringify(evidence.retrieval).includes(turn.content));
  assert.deepEqual(evidence.context.chunk_ids, [chunk]);
  assert.deepEqual(evidence.cited.chunk_ids, [chunk]);
  assert.deepEqual(evidence.citation_occurrences.map(c => [c.number,c.chunk_id,c.answer_offset]), [[1,chunk,turn.offset]]);
  assert.equal(evidence.support_verification.status, 'not_performed');
  assert.deepEqual(evidence.citations[0].locator, turn.locator);
  // Isolate the click from any automatic preview started in desktop comparison mode.
  await checkAnswer(page, turn);
  await button(page, '阅读').click();
  await panel(page).waitFor({state:'hidden'});
  const [original] = await Promise.all([
    page.waitForResponse(r => pathOf(r) === preview && r.ok()), showSource(page, turn),
  ]);
  assert.equal(await original.request().headerValue('X-Library-Member'), member_id);
  assert.deepEqual((await original.json()).sections.map(s => s.text), [turn.content]);
  await snapshot(page, 'trusted-source-desktop');
  await policy(page).selectOption('strict');
  await policy(page).selectOption('smart');
  await checkAnswer(page, turn);
  await analyze(page, turn);
  await snapshot(page, 'trusted-analysis-desktop');
  await button(page, '阅读').click();
  console.log('PASS refreshed session, original scope, persisted trace, verified marker position and authorized text');
}

async function switchQuickly(page, slow, current) {
  await reloadSessions(page, [slow,current]);
  const match = url => url.pathname === historyPath(slow);
  const held = Promise.withResolvers();
  await page.route(match, route => held.resolve(route), {times:1});
  const [route] = await Promise.all([
    held.promise, page.waitForRequest(req => pathOf(req) === historyPath(slow)), session(page, slow).click(),
  ]);
  // Wait for a genuine response, then let the second conversation win before delivery.
  const response = await route.fetch();
  assert.equal(response.status(), 200);
  assert.equal((await response.json()).session_id, slow.id);
  try {
    await session(page, current).click();
    await checkAnswer(page, current);
  } finally {
    await route.fulfill({response});
  }
  const delivered = await route.request().response();
  if (delivered) await delivered.finished(); // Cancellation is also valid.
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  await checkAnswer(page, current);
  assert.ok(!(await page.locator('.thread').textContent()).includes(slow.content));
  await analyze(page, current);
  await button(page, '阅读').click();
  console.log('PASS delayed history cannot overwrite the latest session or trace');
}

async function mobile(page, turn) {
  await page.setViewportSize({width:390,height:844});
  await button(page, '展开侧栏').tap();
  await session(page, turn).tap();
  await checkAnswer(page, turn);
  await snapshot(page, 'trusted-reading-mobile');
  await showSource(page, turn);
  assert.equal(await input(page).isVisible(), false);
  await snapshot(page, 'trusted-source-mobile');
  await analyze(page, turn);
  await snapshot(page, 'trusted-analysis-mobile');
  await button(page, '阅读').tap();
  await checkAnswer(page, turn);
  await input(page).fill('受限草稿');
  await button(page, '对照').tap();
  await panel(page).locator('blockquote').filter({hasText:turn.content}).waitFor();
  console.log('PASS 390x844 session, reading, citation, analysis and comparison');
}

async function revoke(alice, bob, origin, library, turns) {
  await button(alice, '移除 bob').click();
  await button(alice, '确认移除').click();
  await button(alice, '移除 bob').waitFor({state:'detached'});
  await bob.evaluate(() => window.dispatchEvent(new Event('focus')));
  await bob.getByRole('alert').filter({hasText:/权限已变更|会话已不可用/}).waitFor();
  await bob.locator('.rail .session').first().waitFor({state:'detached'});
  assert.equal(await bob.locator('.thread article, aside[aria-label="核对面板"] blockquote').count(), 0);
  const workspace = await bob.locator('#workspace').textContent();
  assert.doesNotMatch(workspace, /受限草稿|海洋碳汇|深海热泉|浮游植物|矿物质/);
  assert.deepEqual(await bob.locator('textarea').evaluateAll(nodes => nodes.map(n => n.value).filter(Boolean)), []);
  for (const turn of turns) {
    assert.ok(!workspace.includes(turn.question) && !workspace.includes(turn.answer));
    assert.equal((await bob.request.get(origin+historyPath(turn)+'?include_scope=true')).status(), 404);
    assert.equal((await bob.request.get(origin+replayPath(turn))).status(), 404);
  }
  const list = await bob.request.get(origin+'/api/v1/chat/sessions');
  assert.deepEqual((await list.json()).sessions, []);
  const {kb, member_id, carbon} = library;
  const preview = `${origin}/api/v1/libraries/${kb}/documents/${carbon.document_id}/versions/${carbon.version_id}/preview`;
  assert.equal((await bob.request.get(preview, {headers:{'X-Library-Member':member_id}})).status(), 404);
  await snapshot(bob, 'trusted-revoked-mobile');
  console.log('PASS revoked titles, messages, draft, traces and source');
}

async function check(browser, origin) {
  const alice = await login(browser, origin, 'alice');
  const bob = await login(browser, origin, 'bob');
  const writes = [];
  bob.on('request', req => {
    const path = pathOf(req);
    if (path.startsWith('/api/v1/') && (req.method() !== 'GET' || /\/chat\/(stream|message)$/.test(path))) {
      writes.push(`${req.method()} ${path}`);
    }
  });
  const onlyQuestions = n => assert.deepEqual(writes, Array(n).fill('POST /api/v1/chat/stream'),
    'History, citations and analysis must be read-only');
  const library = await grant(alice, bob, origin);
  const {kb, carbon, vent} = library;
  await bob.getByLabel('选择 深海热泉.md').uncheck();
  await button(bob, '进入问答').click();
  assert.equal(await policy(bob).inputValue(), 'smart');
  await policy(bob).selectOption('strict');
  const first = await ask(bob, '海洋碳汇如何形成？', kb, carbon, 'strict');
  await replay(bob, library, first);
  onlyQuestions(1);
  const follow = await ask(bob, '哪些物质下沉到深海？', kb, carbon, 'smart', first);
  await checkAnswer(bob, first);
  await analyze(bob, follow);
  await button(bob, '阅读').click();
  console.log('PASS strict to smart follow-up, same session and document subset, new trace');

  await button(bob, '新建对话').click();
  await button(bob, '资料范围').click();
  const scope = bob.getByRole('dialog', {name:'资料范围'});
  await scope.getByLabel(carbon.filename).uncheck();
  await scope.getByLabel(vent.filename).check();
  await button(scope, '应用范围').click();
  const other = await ask(bob, '深海热泉的矿物质来自哪里？', kb, vent, 'smart');
  assert.notEqual(other.id, first.id);
  await switchQuickly(bob, first, other);
  await mobile(bob, first);
  onlyQuestions(3);
  await revoke(alice, bob, origin, library, [first,follow,other]);
  onlyQuestions(3);
  assert.deepEqual(issues, []);
  console.log('PASS trusted chat: exactly three stream requests');
}

withServer(async origin => {
  const browser = await chromium.launch({executablePath:process.env.CHROME_PATH || (existsSync(chrome) ? chrome : undefined)});
  try { await check(browser, origin); }
  finally { await browser.close(); }
}).catch(error => { console.error(error, issues); process.exitCode = 1; });
