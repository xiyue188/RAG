// Run after a Vite build. Nothing is sent outside the loopback test process.
const {chromium} = require('playwright');
const {spawn} = require('node:child_process');
const {once} = require('node:events');
const {createInterface} = require('node:readline');
const {mkdirSync, mkdtempSync} = require('node:fs');
const {resolve, join} = require('node:path');
const assert = require('node:assert/strict');
const root = resolve(__dirname, '../..');
const build = resolve(process.argv[2] || join(root,'frontend-vue/dist'));
const python = process.env.TEST_PYTHON || join(root, 'venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
const tmp = join(root, '.tmp');
mkdirSync(tmp, {recursive:true});
const dir = mkdtempSync(join(tmp, 'identity-e2e-'));
let server, origin;

async function start() {
  server = spawn(python, ['-u', 'tests/identity_browser_server.py', dir, origin ? new URL(origin).port : '0', build, '--library'],
    {cwd:root, windowsHide:true, stdio:['pipe','pipe','inherit']});
  const lines = createInterface({input:server.stdout});
  try {
    for await (const line of lines) {
      if (line.startsWith('LOCAL_READY ')) {
        const url = line.split(' ')[1];
        if (origin) assert.equal(url, origin);
        origin = url;
        console.log('READY', origin);
        return;
      }
    }
    throw new Error('test server did not start');
  } finally { lines.close(); server.stdout.resume(); }
}

async function stop() {
  if (!server || server.exitCode !== null) return;
  const closed = once(server, 'exit');
  server.stdin.end();
  assert.equal((await closed)[0], 0);
}

const issues = [];
async function pageFor(context, width, height) {
  const page = await context.newPage();
  page.setDefaultTimeout(9000);
  page.on('pageerror', e => issues.push(e.message));
  page.on('console', m => {
    if (['error','warning'].includes(m.type()) && !/Failed to load resource/.test(m.text())) issues.push(m.text());
  });
  page.on('request', req => {
    if (new URL(req.url()).pathname.startsWith('/api/v1/documents')) issues.push('unexpected local document request');
  });
  await page.setViewportSize({width,height});
  await page.goto(origin);
  assert.equal(await page.title(), 'DeepBlue Brain');
  assert.equal(await page.locator('vite-error-overlay').count(), 0);
  return page;
}

async function login(page, name) {
  await page.fill('#username', name);
  await page.fill('#password','only synthetic password');
  await page.click('#submit');
  await page.waitForSelector('#workspace');
  assert.equal(await page.locator('.account').textContent(), name);
  assert.equal(await page.evaluate(() => document.cookie), '');
}

const events = body => body.split(/\r?\n/).filter(line => line.startsWith('data: ')).map(line => JSON.parse(line.slice(6)));

function confirmed(frames) {
  const first = frames[0], last = frames.at(-1);
  assert.equal(first.type, 'connected');
  assert.match(first.data.session_id, /^\S+$/);
  assert.match(first.data.trace_id, /^\S+$/);
  assert.equal(last.type, 'done');
  assert.equal(last.data.success, true);
  assert.equal(last.data.trace_id, first.data.trace_id);
  return {id:first.data.session_id, trace:first.data.trace_id};
}

async function ask(page, question) {
  const input = page.getByLabel('问题', {exact:true});
  await input.fill(question);
  const result = page.waitForResponse(r => r.url().endsWith('/chat/stream'));
  await input.press('Enter');
  const response = await result;
  assert.equal(response.status(), 200);
  const receipt = confirmed(events(await response.text()));
  const article = page.locator('.thread article').last();
  await article.getByText('fixed response '+question, {exact:true}).waitFor();
  await article.getByText('通用知识，未启用检索', {exact:true}).waitFor();
  return {...receipt, sent:response.request().postDataJSON()};
}

async function recoverInterrupted(page, previous) {
  const api = origin + '/api/v1';
  const stream = api + '/chat/stream';
  const lookup = /\/api\/v1\/(runs|chat\/history)\//;
  const calls = [];
  const track = request => {
    if (request.url() === stream || lookup.test(request.url())) calls.push(request);
  };
  const release = Promise.withResolvers();
  let committed;
  // Only the browser loses the tail. The fixture commits the real question exactly once.
  await page.route(stream, async route => {
    const response = await route.fetch();
    committed = events(await response.text());
    const first = committed.find(event => event.type === 'answer_chunk');
    const body = [committed[0], first].map(event => `data: ${JSON.stringify(event)}\n\n`).join('');
    await route.fulfill({response, body});
  }, {times:1});
  // Hold the first lookup, including a premature history read, until the partial UI has been checked.
  await page.route(lookup, async route => {
    await release.promise;
    await route.continue();
  }, {times:1});
  page.on('request', track);
  try {
    const input = page.getByLabel('问题', {exact:true});
    const question = 'delta [1]';
    const article = page.locator('.thread article').last();
    await input.fill(question);
    const [truncated] = await Promise.all([
      page.waitForResponse(stream), page.waitForRequest(lookup), input.press('Enter'),
    ]);
    assert.equal(truncated.status(), 200);
    const {id, trace} = confirmed(committed);
    assert.equal(id, previous.id);
    assert.notEqual(trace, previous.trace);
    const sent = truncated.request().postDataJSON();
    assert.equal(sent.session_id, id);
    assert.equal(sent.question, question);
    const chunks = committed.filter(event => event.type === 'answer_chunk');
    const answer = chunks.map(event => event.data.content).join('');
    assert.ok(chunks.length > 1 && chunks[0].data.content.trim() && answer.endsWith(question));
    assert.deepEqual(events(await truncated.text()), [committed[0], chunks[0]]);
    await article.getByText('完成状态未确认', {exact:true}).waitFor();
    assert.equal((await article.locator('.answer').innerText()).trim(), chunks[0].data.content.trim());
    assert.equal(await button(article, '追踪摘要').count(), 0);
    const run = api + '/runs/' + trace;
    const history = api + '/chat/history/' + id;
    assert.deepEqual(calls.map(r => r.url()), [stream, run]);
    release.resolve();
    await article.getByText('通用知识，未启用检索', {exact:true}).waitFor();
    assert.equal((await article.locator('.answer').innerText()).trim(), answer.trim());
    assert.equal(await article.locator('.citation-marker,.byline button').count(), 0);
    await button(article, '追踪摘要').click();
    const panel = page.getByLabel('核对面板');
    await panel.getByText(trace, {exact:true}).waitFor();
    const fields = await panel.locator('dt').evaluateAll(rows => Object.fromEntries(
      rows.map(row => [row.textContent, row.nextElementSibling.textContent])));
    assert.equal(fields['来源'], '通用知识，未启用检索');
    assert.equal(fields['被引'], '0');
    assert.equal(await panel.locator('.source').count(), 0);
    assert.deepEqual(calls.map(r => [r.method(), r.url()]), [['POST',stream], ['GET',run], ['GET',history], ['GET',run+'/replay']]);
    const replay = await (await calls[3].response()).json();
    assert.equal(replay.trace_id,trace);
    assert.equal(replay.context_evidence.source,'disabled');
    const owner = await calls[0].headerValue('X-Workspace-User');
    assert.ok(owner);
    for (const request of calls.slice(1)) assert.equal(await request.headerValue('X-Workspace-User'), owner);
    const status = await calls[1].response(), saved = await calls[2].response();
    assert.equal(status.status(), 200);
    assert.deepEqual(await status.json(), {trace_id:trace, status:'ok', stage:'complete', session_id:id});
    assert.equal(saved.status(), 200);
    const {session_id, history:rows} = await saved.json();
    assert.equal(session_id, id);
    assert.equal(rows.at(-2).content, question);
    assert.equal(rows.at(-1).metadata.trace_id, trace);
    assert.equal(rows.at(-1).content, answer);
    console.log('PASS committed SSE truncated after first chunk, one POST, same-trace run, history and persisted source');
    return {trace, answer};
  } finally {
    release.resolve();
    page.off('request', track);
  }
}

async function snapshot(page, name) {
  if (process.env.SHOTS) await page.screenshot({path:join(process.env.SHOTS, name+'.png')});
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  assert.deepEqual(await page.evaluate(() => [...document.querySelectorAll('.reading,.desk,.entry,.catalogue,.tools,.surface')]
    .filter(e => e.clientWidth && e.scrollWidth > e.clientWidth + 1).map(e => e.className)), []);
}

const button = (page, name) => page.getByRole('button', {name, exact:true});
async function directory(page) {
  if (await button(page,'展开侧栏').isVisible()) await button(page,'展开侧栏').click();
  await button(page,'知识库管理').click();
}

async function checkLibrary(alice,bob) {
  const click = name => button(alice, name).click();
  const me = await (await bob.request.get(origin + '/api/v1/auth/me')).json();
  await button(bob, '展开侧栏').click();
  await bob.locator('.account').click();
  const profile = bob.getByRole('dialog');
  await profile.getByText(me.id, {exact:true}).waitFor();
  await snapshot(bob, 'my-account-mobile');
  await bob.keyboard.press('Escape');
  await profile.waitFor({state:'hidden'});
  await directory(alice);
  await alice.locator('.kb').filter({hasText:'海洋科学'}).click();
  await alice.locator('.catalogue').waitFor();
  assert.ok((await alice.locator('.catalogue .jacket-action').first().boundingBox()).width <= 152);
  await snapshot(alice,'library-desktop');
  await click('成员');
  await click('添加成员');
  const login = alice.getByLabel('登录名',{exact:true});
  const number = alice.getByLabel('账号编号',{exact:true});
  const submit = button(alice,'核对并添加');
  await login.fill('carol');
  assert.ok(await submit.isDisabled());
  await number.fill(me.id);
  assert.equal(await alice.getByLabel('库内角色').inputValue(), 'viewer');
  const write = () => alice.waitForResponse(r => r.url().endsWith('/members') && r.request().method() === 'PUT');
  const [mismatch] = await Promise.all([write(), submit.click()]);
  assert.equal(mismatch.status(), 404);
  await alice.getByRole('dialog').getByText(/登录名与账号编号不匹配/).waitFor();
  assert.equal(await number.inputValue(), me.id);
  assert.equal(await alice.locator('.member.entry').count(), 1);
  await snapshot(alice,'wrong-account');
  await login.fill(' BOB ');
  const [added] = await Promise.all([write(), submit.click()]);
  assert.equal(added.status(), 200);
  assert.deepEqual(added.request().postDataJSON(), {username:'bob', account_id:me.id, role:'viewer'});
  assert.ok(!(await added.text()).includes(me.id));
  await button(alice,'移除 bob').waitFor();
  assert.ok(!(await alice.locator('#workspace').textContent()).includes(me.id));
  console.log('PASS account number, valid-name mismatch, corrected pair, private member row');
  await click('移除 bob');
  await click('确认移除');
  await button(alice,'移除 bob').waitFor({state:'detached'});
  await click('添加成员');
  await login.fill('bob');
  await number.fill(me.id);
  const membersUrl = added.url();
  const requests = [];
  const loseReceipt = async route => {
    const method = route.request().method();
    requests.push(method);
    if (method !== 'PUT') return route.continue();
    const committed = await route.fetch();
    assert.equal(committed.status(), 200);
    assert.notEqual((await committed.json()).member_id, (await added.json()).member_id);
    await route.abort('connectionclosed');
  };
  await alice.route(membersUrl, loseReceipt);
  await submit.click();
  await alice.getByRole('alert').filter({hasText:'添加结果未确认'}).waitFor();
  await button(alice,'刷新核对').click();
  await button(alice,'移除 bob').waitFor();
  assert.deepEqual(requests,['PUT','GET']);
  await alice.unroute(membersUrl, loseReceipt);
  if (await alice.getByRole('dialog').isVisible()) await alice.keyboard.press('Escape');
  console.log('PASS dropped grant receipt, fresh grant ID, read-only reconciliation');
  await directory(bob);
  await bob.locator('.kb').filter({hasText:'海洋科学'}).click();
  await bob.locator('.catalogue').waitFor();
  assert.equal(await button(bob,'成员').count(),0);
  await bob.getByLabel('选择 深海热泉.md').uncheck();
  await snapshot(bob,'library-mobile');
  await button(bob,'进入问答').click();
  const input = bob.getByLabel('问题',{exact:true});
  await input.waitFor();
  await snapshot(bob,'scoped-opening');
  const askInLibrary = async text => {
    await input.fill(text);
    const stream = bob.waitForResponse('**/chat/stream');
    await input.press('Enter');
    const response = await stream;
    assert.equal(response.status(),200);
    confirmed(events(await response.text()));
    return response.request().postDataJSON();
  };
  const scoped = await askInLibrary('核对资料');
  assert.equal(scoped.document_ids.length,1);
  assert.ok(scoped.kb_id && scoped.use_retrieval && scoped.enable_citation && !scoped.session_id);
  await bob.locator('.answer .citation-marker').first().click();
  await bob.locator('.source').getByText(/海洋碳汇.md/).waitFor();
  assert.doesNotMatch(await bob.locator('body').innerText(), /深海热泉/);
  await snapshot(bob,'source-mobile');
  await button(bob,'阅读').click();
  await directory(bob);
  await button(bob,'清空').click();
  await bob.getByText('未选文档 · 无文档依据', {exact:true}).waitFor();
  assert.equal(await bob.locator('.catalogue input:checked').count(),0);
  assert.equal(await bob.locator('.catalogue .read-doc').count(),2);
  assert.ok(await button(bob, '清空').isDisabled());
  await snapshot(bob,'empty-selection');
  await button(bob,'进入问答').click();
  const none = await askInLibrary('空选核对');
  assert.deepEqual(none.document_ids,[]);
  assert.equal(none.kb_id,scoped.kb_id);
  assert.ok(!none.session_id);
  await bob.getByText('通用知识，未找到可用文档依据',{exact:true}).waitFor();
  await input.fill('受限草稿');
  await click('移除 bob');
  await click('确认移除');
  await button(alice,'移除 bob').waitFor({state:'detached'});
  await bob.evaluate(() => window.dispatchEvent(new Event('focus')));
  await bob.getByRole('alert').filter({hasText:'权限已变更'}).waitFor();
  assert.equal(await bob.locator('.answer,textarea,.source').count(),0);
  assert.doesNotMatch(await bob.locator('#workspace').textContent(), /受限草稿|海洋碳汇|空选核对/);
  await snapshot(bob,'revoked-mobile');
  console.log('PASS published library, member grant, selection, citation, empty selection, revocation');
}

async function check(browser) {
  const a = await browser.newContext(), b = await browser.newContext();
  const alice = await pageFor(a,1440,900), bob = await pageFor(b,390,844);
  await alice.waitForSelector('#login');
  await snapshot(alice,'login-desktop');
  await bob.click('#palette');
  await bob.click('#pine');
  await snapshot(bob,'login-phone');
  await login(alice,'alice');
  await login(bob,'bob');
  assert.equal(await button(alice, '知识库管理').count(), 1, 'Missing account directory');
  await alice.getByRole('heading', {name:/想从资料中了解什么\s*\?/}).waitFor();
  assert.ok(await alice.locator('.frontispiece').evaluate(canvas => {
    const copy = canvas.cloneNode(false);
    const ctx = copy.getContext('2d');
    ctx.drawImage(canvas,0,0);
    const data = ctx.getImageData(0,0,canvas.width,canvas.height).data;
    const ink = data.filter((v,i) => i % 4 === 3 && v).length;
    return ink > 20000 && ink < canvas.width * canvas.height * .9;
  }));
  assert.equal(await alice.locator('.prompts button').count(), 3);
  await button(alice, '知识库管理').click();
  await button(alice, '新建知识库').first().click();
  await alice.getByLabel('知识库名称').fill('个人读书笔记');
  await button(alice, '创建').click();
  await alice.getByRole('heading',{name:'个人读书笔记'}).waitFor();
  await button(alice, '新建对话').click();
  await button(alice, '资料范围').click();
  await button(alice, '不使用知识库').click();
  await snapshot(alice,'workspace-desktop');
  const first = await ask(alice, 'alpha');
  assert.equal('session_id' in first.sent, false);
  assert.equal(first.sent.use_retrieval, false);
  const second = await ask(alice, 'beta');
  assert.equal(second.sent.session_id, first.id);
  assert.equal(second.id, first.id);
  assert.notEqual(second.trace, first.trace);
  const summary = alice.getByRole('button',{name:'追踪摘要'}).last();
  if (await summary.getAttribute('aria-expanded') === 'false') await summary.click();
  await alice.locator('dd').getByText(second.trace,{exact:true}).waitFor();
  const recovered = await recoverInterrupted(alice, second);
  const other = await ask(bob, 'gamma');
  assert.notEqual(other.id, first.id);
  await snapshot(bob,'workspace-phone');
  const history = origin + '/api/v1/chat/history/' + first.id;
  assert.equal((await b.request.get(history)).status(), 404);
  await stop();
  await start();
  const records = (await (await a.request.get(history)).json()).history;
  assert.equal(records.length,6);
  assert.equal(records[1].metadata.trace_id,first.trace);
  assert.equal(records[3].metadata.trace_id,second.trace);
  assert.equal(records[5].metadata.trace_id,recovered.trace);
  assert.equal(records[5].content,recovered.answer);
  await bob.reload();
  await bob.waitForSelector('#workspace');
  await checkLibrary(alice,bob);
  const tab = await pageFor(a,820,1040);
  await tab.waitForSelector('#workspace');
  await tab.fill('[aria-label="问题"]','private draft');
  await alice.route('**/auth/logout', r => r.fulfill({status:503}), {times:1});
  await alice.click('#logout');
  await alice.click('#confirm');
  for (const p of [alice,tab]) {
    await p.waitForSelector('#retry');
    assert.equal(await p.locator('#workspace').count(),0);
    assert.doesNotMatch(await p.locator('body').innerText(), /alpha|beta|delta|private draft/);
  }
  await alice.reload();
  await alice.click('#retry');
  await alice.waitForSelector('#login');
  await tab.waitForSelector('#login');
  await alice.goto(origin+'/live');
  await alice.goBack();
  await alice.waitForSelector('#login');
  await login(alice, 'bob');
  assert.equal(await alice.locator('[aria-label="问题"]').inputValue(), '');
  assert.doesNotMatch(await alice.locator('body').innerText(), /alpha|beta|delta|private draft/);
  await alice.click('#logout');
  await alice.click('#confirm');
  await alice.waitForSelector('#login');
  assert.equal((await a.request.get(origin+'/api/v1/auth/me')).status(),401);
  assert.equal((await b.request.get(origin+'/api/v1/auth/me')).status(),200);
  await b.request.post(origin+'/api/v1/auth/logout', {headers:{Origin:origin}});
  await bob.evaluate(() => window.dispatchEvent(new Event('focus')));
  await bob.waitForSelector('#login');
  assert.match(await bob.locator('#notice').innerText(), /过期/);
  assert.deepEqual(issues, []);
  console.log('PASS Vue + FastAPI, two accounts, stream, restart, traces, multi-tab logout, back, expiry');
}

(async () => {
  const browser = await chromium.launch({executablePath:process.env.CHROME_PATH});
  try { await start(); await check(browser); }
  finally { await browser.close(); await stop(); }
})().catch(error => { console.error(error, issues); process.exitCode = 1; });
