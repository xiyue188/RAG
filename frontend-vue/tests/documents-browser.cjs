// From frontend-vue: npm run build -- --outDir ../.tmp/docs-browser-check
// node tests/documents-browser.cjs [build]. SHOTS, CHROME_PATH and TEST_PYTHON are optional.
'use strict';
const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const { once } = require('node:events');
const { existsSync, mkdirSync, mkdtempSync } = require('node:fs');
const { tmpdir } = require('node:os');
const { join, resolve } = require('node:path');
const { createInterface } = require('node:readline');
const { chromium } = require('playwright');

const root = resolve(__dirname, '../..');
const build = resolve(process.argv[2] || join(root, '.tmp/docs-browser-check'));
const python = process.env.TEST_PYTHON || join(root, 'venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
const chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const shots = process.env.SHOTS || mkdtempSync(join(tmpdir(), 'docs-browser-'));
const library = '近岸潮位观测';
const filename = '近岸潮位观测站逐日水位与校核记录.txt';
const original = '东岸站潮位记录为二十厘米。';
const revised = '东岸站潮位修正为九十厘米。';
const button = (scope, name) => scope.getByRole('button', { name, exact:true });
const jobs = page => button(page, /^处理记录/);
const record = (page, task) => page.locator('.job').filter({has:page.getByTitle(task.task_id, {exact:true})});
const uploads = [];
const issues = [];
let origin;

async function withServer(folder, run, ...flags) {
  const port = origin ? new URL(origin).port : '0';
  const server = spawn(python, ['-u', 'tests/identity_browser_server.py', folder, port, build, '--library', ...flags],
    { cwd:root, windowsHide:true, stdio:['pipe', 'pipe', 'inherit'] });
  const closed = once(server, 'close');
  const lines = createInterface({ input:server.stdout });
  try {
    for await (const line of lines) {
      if (!line.startsWith('LOCAL_READY ')) continue;
      const url = line.split(' ')[1];
      assert.match(url, /^http:\/\/127\.0\.0\.1:\d+$/);
      if (origin) assert.equal(url, origin);
      origin = url;
      console.log('READY', origin);
      lines.close();
      server.stdout.resume();
      return await run(() => server.stdin.write('release\n'));
    }
    throw new Error('Browser fixture exited before LOCAL_READY');
  } finally {
    server.stdin.end();
    assert.equal((await closed)[0], 0, 'Browser fixture failed');
  }
}

async function account(browser, name, width, height) {
  const page = await browser.newPage({ viewport:{width, height}, hasTouch:width < 780,
    reducedMotion:'reduce', serviceWorkers:'block' });
  page.setDefaultTimeout(12000);
  page.on('pageerror', error => issues.push(error.message));
  page.on('console', msg => {
    if (msg.location().url === origin + '/api/v1/auth/me' && /401/.test(msg.text())) return;
    if (['warning', 'error'].includes(msg.type())) issues.push(msg.text());
  });
  await page.route('**/*', route => {
    const url = new URL(route.request().url());
    if (url.pathname.endsWith('/uploads')) uploads.push(route.request().url());
    if (name === 'carol' && /\/(uploads|tasks)(\/|$)/.test(url.pathname)) issues.push('Viewer queried writer data');
    if (url.origin === origin && !url.pathname.startsWith('/api/v1/documents')) return route.continue();
    issues.push(`Unexpected URL ${url.origin}${url.pathname}`);
    return route.abort();
  });
  await page.goto(origin);
  assert.equal(page.url(), origin + '/');
  assert.equal(await page.title(), 'DeepBlue Brain');
  await page.fill('#username', name);
  await page.fill('#password', 'only synthetic password');
  await page.click('#submit');
  await page.locator('#workspace').waitFor();
  assert.equal(await page.locator('.account').textContent(), name);
  return page;
}

async function snapshot(page, name) {
  await page.screenshot({ path:join(shots, name + '.png'), animations:'disabled' });
  assert.equal(await page.locator('vite-error-overlay').count(), 0);
  const clipped = await page.evaluate(() => {
    const nodes = document.querySelectorAll('html,main,.surface,.page,.container,.title,.tabs,.catalogue,.entry,.inspector,.paper,.job,dialog[open],.inside,.actions');
    return [...nodes].filter(el => {
      if (!el.clientWidth) return false;
      const box = el.getBoundingClientRect();
      return el.scrollWidth > el.clientWidth + 1 || (el.matches('dialog') &&
        (box.left < -1 || box.right > innerWidth + 1 || box.top < -1 || box.bottom > innerHeight + 1));
    }).map(el => [el.tagName, el.className, el.scrollWidth, el.clientWidth]);
  });
  assert.deepEqual(clipped, [], `Overflow in ${name}`);
}

async function directory(page) {
  if (await button(page, '展开侧栏').isVisible()) await button(page, '展开侧栏').click();
  await button(page, '知识库管理').click();
}

async function createLibrary(owner) {
  await directory(owner);
  await button(owner, '新建知识库').click();
  await owner.getByLabel('知识库名称').fill(library);
  const created = owner.waitForResponse(r => r.url().endsWith('/libraries') && r.request().method() === 'POST');
  await button(owner, '创建').click();
  const response = await created;
  assert.equal(response.status(), 201);
  await owner.getByRole('heading', {name:library, exact:true}).waitFor();
  await owner.getByText('暂无已发布文档').waitFor();
  await snapshot(owner, 'empty-desktop');
  await owner.setViewportSize({width:390, height:844});
  await snapshot(owner, 'empty-mobile');
  await owner.setViewportSize({width:1440, height:900});
  assert.equal(await button(owner, '上传文档').count(), 1, 'Owner cannot upload to an empty account library');
  return (await response.json()).kb_id;
}

async function grant(owner, base, target, role) {
  const {username, id:account_id} = await get(target, origin + '/api/v1/auth/me');
  const response = await owner.request.put(base + '/members', { headers:{Origin:origin}, data:{username, account_id, role} });
  assert.equal(response.status(), 200);
  const member = await response.json();
  assert.equal(member.role, role);
  assert.ok(member.member_id);
  return {'X-Library-Member':member.member_id};
}

async function openLibrary(page) {
  await page.locator('#workspace').waitFor();
  await directory(page);
  await page.locator('.kb').filter({hasText:library}).click();
  await page.getByRole('heading', {name:library, exact:true}).waitFor();
}

async function get(page, url, headers) {
  const response = await page.request.get(url, {headers});
  assert.equal(response.status(), 200, `GET ${url}: ${response.status()}`);
  return response.json();
}

async function chooseDuringRecheck(page, base, file) {
  const [picker] = await Promise.all([
    page.waitForEvent('filechooser'), button(page, /选择文件或拖到这里/).click(),
  ]);
  // Native pickers can return focus before delivering files. Delay the real directory read.
  const gate = Promise.withResolvers();
  const list = base + '/documents';
  await page.route(list, async route => {
    await gate.promise;
    await route.fallback();
  }, {times:1});
  try {
    await Promise.all([page.waitForRequest(list), page.evaluate(() => window.dispatchEvent(new Event('focus')))]);
    await picker.setFiles(file);
    assert.equal(await page.getByRole('dialog').count(), 0, 'Intake reopened before access was verified');
  } finally { gate.resolve(); }
}

async function upload(editor, base, headers, buffer, target, failed) {
  await button(editor, failed ? '重试' : '上传文档').press('Enter');
  const dialog = editor.getByRole('dialog');
  const files = dialog.locator('input[type=file]');
  const submit = button(dialog, failed ? '确认重试' : '开始处理');
  const file = {name:filename, mimeType:'text/plain', buffer};
  if (failed) {
    await files.setInputFiles({...file, name:'另一个文件.txt'});
    await dialog.getByText(/同名文件/).waitFor();
    assert.ok(await submit.isDisabled(), 'Retry accepted another filename');
  }
  if (target) await files.setInputFiles(file);
  else await chooseDuringRecheck(editor, base, file);
  await dialog.getByText(filename, {exact:true}).waitFor();
  const confirm = dialog.getByRole('checkbox');
  if (target) {
    assert.ok((await dialog.innerText()).includes(target.version_id.slice(0, 8)), 'Missing replacement target');
    assert.ok(await submit.isDisabled() && !await confirm.isChecked(), 'Replacement was pre-approved');
    await snapshot(editor, failed ? 'retry-mobile' : 'replace-mobile');
    await confirm.press('Space');
    assert.ok(await confirm.isChecked());
  } else {
    assert.equal(await confirm.count(), 0);
    await snapshot(editor, 'upload-mobile');
  }
  const received = editor.waitForResponse(base + '/uploads');
  await submit.click();
  const response = await received;
  assert.equal(response.status(), 202, await response.text());
  assert.equal(await response.request().headerValue('X-Library-Member'), headers['X-Library-Member']);
  const task = await response.json();
  assert.equal(task.filename, filename);
  assert.equal(task.size_bytes, buffer.length);
  assert.equal(task.expected_version, target?.version_id ?? null);
  assert.equal(task.retry_of, failed?.task_id ?? null);
  if (target) assert.equal(task.document_id, target.document_id);
  assert.ok(task.task_id && task.operation_id);
  return task;
}

async function terminal(editor, base, headers, task, expected) {
  const detail = base + '/tasks/' + task.task_id;
  const row = record(editor, task);
  await row.getByText(expected === 'error' ? '处理失败' : '已发布', {exact:true}).waitFor();
  const saved = await get(editor, detail, headers);
  assert.equal(saved.operation_id, task.operation_id);
  assert.equal(saved.status, expected, JSON.stringify(saved));
  if (expected === 'error') {
    assert.ok(saved.error && !saved.version_id);
    await button(row, '重试').waitFor();
    assert.ok((await row.innerText()).includes(saved.error));
  } else {
    assert.ok(saved.document_id && saved.version_id && saved.chunk_count === 1);
    await row.getByTitle(saved.version_id, {exact:true}).filter({hasText:'当前版本'}).waitFor();
    await button(editor, '文档').click();
    await editor.locator('.read-doc').filter({hasText:saved.version_id.slice(0, 8)}).waitFor();
  }
  return saved;
}

const previewUrl = (base, doc) => `${base}/documents/${doc.document_id}/versions/${doc.version_id}/preview`;

async function preview(page, base, headers, doc, text, name) {
  const row = page.locator('.catalogue .read-doc').filter({hasText:filename});
  await row.waitFor();
  await row.scrollIntoViewIfNeeded();
  const top = await page.locator('.page').evaluate(el => el.scrollTop);
  assert.ok((await row.innerText()).includes(doc.version_id.slice(0, 8)));
  const narrow = page.viewportSize().width <= 980;
  if (narrow) await row.tap();
  else await row.click();
  const detail = page.getByLabel('文档详情', {exact:true});
  await detail.getByText(text, {exact:true}).waitFor();
  assert.equal(await row.isVisible(), !narrow);
  if (!narrow) {
    const list = await page.locator('.catalogue').boundingBox();
    assert.ok(list.x + list.width <= (await detail.boundingBox()).x + 1, 'Detail overlaps catalogue');
  }
  await snapshot(page, name + '-detail');
  const loaded = page.waitForResponse(previewUrl(base, doc));
  await button(page, '查看原文').click();
  const response = await loaded;
  assert.equal(response.status(), 200);
  assert.equal(await response.headerValue('Cache-Control'), 'no-store');
  assert.equal(await response.request().headerValue('X-Library-Member'), headers?.['X-Library-Member'] ?? null);
  const dialog = page.getByRole('dialog');
  await dialog.getByText(text, {exact:true}).waitFor();
  assert.ok((await dialog.innerText()).includes(doc.version_id));
  assert.match(await dialog.innerText(), /第\s*1\s*段/);
  assert.ok(!(await dialog.innerText()).includes(text === original ? revised : original));
  const data = await response.json();
  assert.equal(data.version_id, doc.version_id);
  assert.equal(data.document_id, doc.document_id);
  assert.deepEqual(data.sections, [{location:'第 1 段', text}]);
  await snapshot(page, name + '-preview');
  await page.keyboard.press('Escape');
  await dialog.waitFor({state:'hidden'});
  assert.ok(await button(page, '查看原文').evaluate(el => el === document.activeElement));
  if (narrow) {
    await button(page, '返回目录').tap();
    await row.waitFor();
    assert.ok(await row.evaluate(el => el === document.activeElement), 'Directory lost keyboard focus');
    assert.ok(Math.abs(await page.locator('.page').evaluate(el => el.scrollTop) - top) <= 1, 'Directory scrolled');
  }
}

async function checkRun(page, run, expected = 200) {
  const response = await page.request.get(origin + '/api/v1/runs/' + run.trace_id);
  assert.equal(response.status(), expected);
  assert.equal(response.headers()['cache-control'], 'no-store');
  assert.deepEqual(await response.json(), expected === 404 ? {detail:'resource_unavailable'} : run);
}

async function ask(page, kb, doc, text, name) {
  await button(page, '进入问答').click();
  const input = page.getByLabel('问题', {exact:true});
  await input.fill('东岸站潮位是多少？');
  const stream = page.waitForResponse(origin + '/api/v1/chat/stream');
  await input.press('Enter');
  const response = await stream;
  assert.equal(response.status(), 200);
  const sent = response.request().postDataJSON();
  assert.equal(sent.kb_id, kb);
  assert.ok(sent.use_retrieval && sent.enable_citation && !sent.session_id);
  const events = (await response.text()).split('\n').filter(line => line.startsWith('data: '))
    .map(line => JSON.parse(line.slice(6)));
  assert.equal(events[0].type, 'connected');
  const {trace_id, session_id} = events[0].data;
  assert.match(trace_id, /^\S+$/);
  assert.match(session_id, /^\S+$/);
  const last = events.at(-1);
  assert.equal(last.type, 'done');
  assert.equal(last.data.success, true);
  assert.equal(last.data.source, 'documents');
  assert.equal(last.data.trace_id, trace_id);
  const citations = events.find(event => event.type === 'citations').data.citations;
  assert.deepEqual(citations.map(c => [c.file, c.chunk_id, c.content]), [[filename, doc.version_id + '_chunk_0', text]]);
  const answer = events.filter(e => e.type === 'answer_chunk').map(e => e.data.content).join('');
  assert.ok(answer.includes(text + '[1]'));
  await page.locator('.answer .citation-marker').click();
  await page.locator('.source').getByText(text, {exact:true}).waitFor();
  assert.ok((await page.locator('.source').innerText()).includes(filename));
  assert.ok(!(await page.locator('#workspace').innerText()).includes(text === original ? revised : original));
  await snapshot(page, name);
  const run = {trace_id, status:'ok', stage:'complete', session_id};
  await checkRun(page, run);
  const history = origin + '/api/v1/chat/history/' + session_id;
  const records = await get(page, history);
  assert.equal(records.session_id, session_id);
  const saved = records.history.at(-1);
  assert.equal(saved.content, answer);
  assert.equal(saved.metadata.trace_id, last.data.trace_id);
  return {history, saved, run};
}

async function exercise(browser, releaseEmbedding) {
  const owner = await account(browser, 'alice', 1440, 900);
  const kb = await createLibrary(owner);
  const base = origin + '/api/v1/libraries/' + kb;
  const editor = await account(browser, 'bob', 390, 844);
  const viewer = await account(browser, 'carol', 320, 568);
  const writer = await grant(owner, base, editor, 'editor');
  const reader = await grant(owner, base, viewer, 'viewer');
  await openLibrary(editor);
  await openLibrary(viewer);
  assert.equal(await button(viewer, '上传文档').count(), 0);
  assert.equal(await jobs(viewer).count(), 0);
  assert.equal(await button(editor, '成员').count(), 0);
  await viewer.getByText('暂无已发布文档').waitFor();
  const denied = await viewer.request.post(base + '/uploads', {headers:{Origin:origin, ...reader},
    multipart:{operation_id:crypto.randomUUID(), file:{name:filename, mimeType:'text/plain', buffer:Buffer.from(original)}}});
  assert.equal(denied.status(), 403);
  const first = await upload(editor, base, writer, Buffer.from(original));
  try {
    assert.equal(first.status, 'pending');
    const waiting = record(editor, first);
    await waiting.getByText(/^(向量化中|处理中)$/).waitFor();
    assert.equal(await button(waiting, '重试').count(), 0);
    await snapshot(editor, 'processing-mobile');
    await viewer.reload();
    await openLibrary(viewer);
    await viewer.getByText('暂无已发布文档').waitFor();
    assert.ok(!(await viewer.locator('#workspace').textContent()).includes(filename));
    assert.equal((await get(editor, base + '/tasks/' + first.task_id, writer)).status, 'running');
  } finally { releaseEmbedding(); }
  const old = await terminal(editor, base, writer, first, 'done');
  await preview(editor, base, writer, old, original, 'editor-mobile');
  console.log('PASS empty library, viewer restrictions, editor upload and preview');

  const bad = await upload(editor, base, writer, Buffer.from([0xff, 0xfe]), old);
  const failed = await terminal(editor, base, writer, bad, 'error');
  await snapshot(editor, 'failed-mobile');
  assert.deepEqual((await get(owner, base + '/tasks')).tasks, []);
  assert.equal((await owner.request.get(base + '/tasks/' + failed.task_id)).status(), 404);
  assert.equal((await viewer.request.get(base + '/tasks', {headers:reader})).status(), 403);
  await owner.reload();
  await openLibrary(owner);
  await preview(owner, base, undefined, old, original, 'owner-desktop');
  await owner.setViewportSize({width:981, height:720});
  await preview(owner, base, undefined, old, original, 'owner-981');
  await viewer.reload();
  await openLibrary(viewer);
  await viewer.click('#palette');
  await viewer.uncheck('#illustrated');
  await viewer.click('#pine');
  await snapshot(viewer, 'reader-320');
  await preview(viewer, base, reader, old, original, 'reader-320');
  const prior = await ask(viewer, kb, old, original, 'original-citation-320');
  await checkRun(editor, prior.run, 404);
  console.log('PASS failed replacement, private receipts, original preview and citation');

  await editor.reload();
  await openLibrary(editor);
  await jobs(editor).click();
  await editor.getByText('处理失败', {exact:true}).waitFor();
  const retry = await upload(editor, base, writer, Buffer.from(revised), old, failed);
  const current = await terminal(editor, base, writer, retry, 'done');
  assert.equal(current.document_id, old.document_id);
  assert.notEqual(current.version_id, old.version_id);
  assert.equal(current.retry_of, failed.task_id);
  assert.equal((await viewer.request.get(previewUrl(base, old), {headers:reader})).status(), 404);
  assert.equal((await viewer.request.get(prior.history)).status(), 404);
  await checkRun(viewer, prior.run, 404);
  await directory(viewer);
  await viewer.locator('.read-doc').filter({hasText:current.version_id.slice(0, 8)}).waitFor();
  await preview(viewer, base, reader, current, revised, 'revised-320');
  const turn = await ask(viewer, kb, current, revised, 'revised-citation-320');
  assert.notEqual(turn.run.trace_id, prior.run.trace_id);
  assert.equal((await owner.request.get(turn.history)).status(), 404);
  await checkRun(owner, turn.run, 404);
  const records = [old, failed, current];
  assert.equal(new Set(records.map(t => t.task_id)).size, 3);
  assert.equal(new Set(records.map(t => t.operation_id)).size, 3);
  for (const page of [owner, editor, viewer]) await page.goto('about:blank');
  console.log('PASS retry after refresh, same logical document, new version and citation, replaced and cross-account runs hidden');
  return {owner, editor, viewer, kb, base, writer, current, records, turn};
}

async function verifyRestart({owner, editor, viewer, kb, base, writer, current, records, turn}) {
  await editor.goto(origin);
  await openLibrary(editor);
  await jobs(editor).click();
  await editor.getByText('处理失败', {exact:true}).waitFor();
  const tasks = (await get(editor, base + '/tasks', writer)).tasks;
  assert.deepEqual(new Map(tasks.map(t => [t.task_id, t])), new Map(records.map(t => [t.task_id, t])));
  assert.equal(tasks.length, 3);
  assert.equal(await editor.locator('.job').count(), 3);
  await record(editor, records[0]).filter({hasText:'已被替换'}).waitFor();
  await record(editor, current).filter({hasText:'当前版本'}).waitFor();
  assert.match(await record(editor, records[1]).innerText(), /处理失败/);
  assert.ok((await record(editor, current).innerText()).includes('重试 #' + current.retry_of.slice(0, 8)));
  await snapshot(editor, 'tasks-after-restart');
  await checkRun(viewer, turn.run);
  assert.deepEqual((await get(viewer, turn.history)).history.at(-1), turn.saved);
  await button(editor, '文档').click();
  await preview(editor, base, writer, current, revised, 'restart-mobile');
  const afterRestart = await ask(editor, kb, current, revised, 'restart-citation-mobile');
  const removal = await owner.request.delete(base + '/members/' + writer['X-Library-Member'], {headers:{Origin:origin}});
  assert.equal(removal.status(), 204);
  await editor.evaluate(() => window.dispatchEvent(new Event('focus')));
  await editor.getByRole('alert').filter({hasText:'权限已变更'}).waitFor();
  const workspace = await editor.locator('#workspace').textContent();
  for (const value of [library, filename, original, revised]) assert.ok(!workspace.includes(value));
  for (const url of [previewUrl(base, current), base + '/tasks/' + current.task_id]) {
    assert.equal((await editor.request.get(url, {headers:writer})).status(), 404);
  }
  assert.equal((await editor.request.get(afterRestart.history)).status(), 404);
  await checkRun(editor, afterRestart.run, 404);
  await checkRun(viewer, turn.run);
  await snapshot(editor, 'revoked-mobile');
  assert.deepEqual(uploads, Array(3).fill(base + '/uploads'), 'Unexpected browser submission');
  console.log('PASS process restart, three receipts, same run and stored answer, revoked editor run hidden, viewer run intact');
}

async function main() {
  assert.ok(existsSync(join(build, 'index.html')), `Missing Vite build: ${build}`);
  mkdirSync(join(root, '.tmp'), {recursive:true});
  const folder = mkdtempSync(join(root, '.tmp/identity-e2e-'));
  const browser = await chromium.launch({ executablePath:process.env.CHROME_PATH || (existsSync(chrome) ? chrome : undefined) });
  console.log('Chromium', browser.version(), 'build', build, 'screenshots', shots);
  try {
    const state = await withServer(folder, release => exercise(browser, release), '--hold-embedding');
    await withServer(folder, () => verifyRestart(state));
    assert.deepEqual(issues, []);
  } catch (error) {
    for (const context of browser.contexts()) {
      const page = context.pages()[0];
      if (page && page.url() !== 'about:blank') {
        await page.screenshot({path:join(shots, `failure-${page.viewportSize().width}.png`)});
      }
    }
    throw error;
  } finally { await browser.close(); }
}

main().catch(error => { console.error(error, issues); process.exitCode = 1; });
