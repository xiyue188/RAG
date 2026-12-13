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
  server = spawn(python, ['-u', 'tests/identity_browser_server.py', dir, origin ? new URL(origin).port : '0', build],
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
    if (req.url().includes('/documents')) issues.push('unexpected local document request');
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
  assert.equal(await page.locator('.account').innerText(), name);
  assert.equal(await page.evaluate(() => document.cookie), '');
}

async function ask(page, question) {
  const input = page.getByLabel('问题', {exact:true});
  await input.fill(question);
  const result = page.waitForResponse(r => r.url().endsWith('/chat/stream'));
  await input.press('Enter');
  const response = await result;
  assert.equal(response.status(), 200);
  const frames = (await response.text()).split('\n').filter(l=>l.startsWith('data: ')).map(l=>JSON.parse(l.slice(6)));
  const last = frames.at(-1);
  assert.equal(last.type, 'done');
  await page.getByText('fixed response '+question, {exact:true}).first().waitFor();
  await page.getByText('通用知识，未启用检索', {exact:true}).first().waitFor();
  return {id:frames[0].data.session_id, trace:last.data.trace_id, sent:response.request().postDataJSON()};
}

async function snapshot(page, name) {
  if (process.env.SHOTS) await page.screenshot({path:join(process.env.SHOTS, name+'.png')});
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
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
  await snapshot(alice,'workspace-desktop');
  const first = await ask(alice, 'alpha');
  assert.equal('session_id' in first.sent, false);
  assert.equal(first.sent.use_retrieval, false);
  const second = await ask(alice, 'beta');
  assert.equal(second.sent.session_id, first.id);
  const summary = alice.getByRole('button',{name:'追踪摘要'});
  if (await summary.getAttribute('aria-expanded') === 'false') await summary.click();
  await alice.locator('dd').getByText(second.trace,{exact:true}).waitFor();
  const other = await ask(bob, 'gamma');
  assert.notEqual(other.id, first.id);
  await snapshot(bob,'workspace-phone');
  const history = origin + '/api/v1/chat/history/' + first.id;
  assert.equal((await b.request.get(history)).status(), 404);
  await stop();
  await start();
  const records = (await (await a.request.get(history)).json()).history;
  assert.equal(records.length,4);
  assert.equal(records[1].metadata.trace_id,first.trace);
  assert.equal(records[3].metadata.trace_id,second.trace);
  await bob.reload();
  await bob.waitForSelector('#workspace');
  const tab = await pageFor(a,820,1040);
  await tab.waitForSelector('#workspace');
  await tab.fill('[aria-label="问题"]','private draft');
  await alice.route('**/auth/logout', r => r.fulfill({status:503}), {times:1});
  await alice.click('#logout');
  await alice.click('#confirm');
  for (const p of [alice,tab]) {
    await p.waitForSelector('#retry');
    assert.equal(await p.locator('#workspace').count(),0);
    assert.doesNotMatch(await p.locator('body').innerText(), /alpha|beta|private draft/);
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
  assert.doesNotMatch(await alice.locator('body').innerText(), /alpha|beta|private draft/);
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
