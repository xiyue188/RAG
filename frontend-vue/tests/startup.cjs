// Exercise the actual built entry, including components that request data on mount.
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const root = path.resolve(process.argv[2] || path.join(__dirname, '../dist'));
const origin = 'http://127.0.0.1:3000';

async function holdDocuments(page) {
  let release;
  const paused = new Promise(resolve => { release = resolve; });
  const requested = page.waitForRequest('**/documents', {timeout:4000});
  await page.route('**/documents', async route => { await paused; await route.fallback(); }, {times:1});
  return {requested, release};
}

async function layout(page, frame) {
  const boxes = await page.evaluate(async () => {
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    function visibleBox(selector) {
      const el = document.querySelector(selector);
      if (!el?.checkVisibility({checkOpacity:true, checkVisibilityCSS:true})) return null;
      const {x,y,width,height} = el.getBoundingClientRect();
      return width && height ? [x,y,width,height] : null;
    }
    return {
      alice: visibleBox('.rail .account'), nav: visibleBox('.rail nav'), main: visibleBox('main'),
      surface: visibleBox('main .surface'), composer: visibleBox('.desk .composer'),
    };
  });
  if (process.env.SHOTS) await page.screenshot({path:path.join(process.env.SHOTS, frame + '.png')});
  return boxes;
}

async function checkNavigation(page, click, input) {
  const mobile = page.viewportSize().width <= 780;
  const prefix = mobile ? 'mobile-' : '';
  assert.equal(await page.locator('.rail .account').textContent(), 'alice');
  const before = await layout(page, prefix + 'before');
  assert.ok(before.main && before.surface && before.composer);
  if (!mobile) assert.ok(before.alice && before.nav);
  const frames = {};
  for (const name of ['智能问答','新建对话']) {
    await input.fill('未发送的草稿');
    if (mobile) {
      // The comparison panel occupies the whole phone. Closing the drawer should reveal reading immediately.
      await click('对照');
      await click('展开侧栏');
    }
    const check = await holdDocuments(page);
    try {
      await click(name);
      await check.requested;
      frames[name] = await layout(page, prefix + name + '-pending');
    } finally { check.release(); }
    await page.locator('[aria-label="资料范围"]:enabled').waitFor({timeout:3000});
    assert.equal(await input.inputValue(), name === '新建对话' ? '' : '未发送的草稿');
    assert.deepEqual(await layout(page, prefix + name + '-done'), before, name + '完成后布局改变');
  }
  assert.deepEqual(frames, {'智能问答':before, '新建对话':before}, '资料复核中工作区跳动或消失');
}

async function check(browser, mode) {
  const page = await browser.newPage();
  const requests = [], errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.route('**/*', route => {
    const url = new URL(route.request().url());
    if (url.origin !== origin) return route.abort();
    const name = url.pathname;
    if (name === '/vite.svg' || name === '/favicon.ico') return route.fulfill({status:204});
    if (name.startsWith('/api/')) {
      requests.push(name);
      if (mode === 'scoped') {
        if (name.endsWith('/libraries')) return route.fulfill({json:{libraries:[{kb_id:'kb',name:'个人笔记',role:'owner'}]}});
        if (name.endsWith('/documents')) return route.fulfill({json:{documents:[{document_id:'D1',filename:'笔记.md',version_id:'V1',chunk_count:1}]}});
      }
      if (mode === 'interrupted' || mode === 'cancel-check' || mode === 'scoped') {
        if (name.endsWith('/chat/sessions')) return route.fulfill({json:{sessions:[],next_cursor:null}});
        if (name.endsWith('/runs/confirmed/replay')) return route.fulfill({json:{session_id:'one',trace_id:'confirmed',
          query:'问题一',answer:'开头和结尾',status:'ok',replay_status:'not_recorded',replay_source:'persisted',context_evidence:null}});
        if (name.endsWith('/mode')) return route.fulfill({json:{mode:'account'}});
        if (name.endsWith('/me')) return route.fulfill({json:{id:'a',username:'alice',role:'user'}});
        if (name.endsWith('/stream')) return route.fulfill({contentType:'text/event-stream',body:[
          {type:'connected',data:{session_id:'one'}}, {type:'answer_chunk',data:{content:'开头'}},
        ].map(event => `data: ${JSON.stringify(event)}\n\n`).join('')});
        if (name.endsWith('/history/one') && mode === 'cancel-check') {
          if (requests.filter(n => n === name).length === 4) return;
          return route.fulfill({status:404});
        }
        if (name.endsWith('/history/one') && requests.filter(n=>n===name).length === 1) return route.fulfill({status:404,json:{detail:'conversation_unavailable'}});
        if (name.endsWith('/history/one')) return route.fulfill({json:{session_id:'one',history:[
          {role:'user',content:'问题一'}, {role:'assistant',content:'开头和结尾',metadata:{trace_id:'confirmed'}},
        ]}});
      }
      if (name.endsWith('/mode') && mode) return route.fulfill({ json: {mode} });
      if (name.endsWith('/me')) return route.fulfill({ status:401 });
      if (name.endsWith('/documents')) return route.fulfill({ json: { documents: [] } });
      if (name.endsWith('/thresholds')) return route.fulfill({ json: { retrieval_min:0.35, answerable_min:0.75 } });
      return route.fulfill({ status:503 });
    }
    return route.fulfill({path:path.join(root, name === '/' ? 'index.html' : name)});
  });
  await page.goto(origin);
  await page.locator('#retry, #login, [aria-label="问题"]').first().waitFor({state:'attached', timeout:8000});
  await page.waitForLoadState('networkidle');
  assert.deepEqual(errors, []);
  assert.equal(requests[0], '/api/v1/auth/mode', JSON.stringify(requests));
  if (mode === 'scoped') {
    const click = name => page.getByRole('button',{name,exact:true}).click({timeout:3500});
    await click('知识库管理');
    await page.locator('.kb').click();
    await click('清空');
    await page.getByLabel('选择 笔记.md').check();
    const directory = await layout(page, 'directory');
    const entry = await holdDocuments(page);
    await click('进入问答');
    await entry.requested;
    assert.deepEqual(await layout(page, 'directory-pending'), directory);
    assert.ok(await page.locator('.library-directory').isVisible());
    assert.equal(await page.locator('.desk').count(), 0);
    entry.release();
    await click('资料范围');
    await click('应用范围');
    const input = page.getByLabel('问题',{exact:true});
    await checkNavigation(page, click, input);
    const desktop = page.viewportSize();
    await page.setViewportSize({width:390,height:844});
    await checkNavigation(page, click, input);
    await page.setViewportSize(desktop);
    await input.fill('问题一');
    const recovery = await holdDocuments(page);
    const request = page.waitForRequest('**/chat/stream');
    await input.press('Enter');
    assert.deepEqual((await request).postDataJSON().document_ids,['D1']);
    await recovery.requested;
    assert.doesNotMatch(await page.locator('#workspace').innerText(), /个人笔记|问题一|开头/);
    const reread = page.waitForResponse('**/auth/me');
    await page.evaluate(() => window.dispatchEvent(new Event('focus')));
    await reread;
    await page.locator('#workspace').waitFor({state:'visible', timeout:3000});
    recovery.release();
    await page.getByText('开头和结尾',{exact:true}).first().waitFor({timeout:4000});
    await click('分析');
    await page.getByText('证据未记录',{exact:true}).waitFor();
    assert.equal(await page.locator('.stages').count(),0);
    await click('对照');
    await page.getByText('未保存证据').waitFor({timeout:3000});
    const answer = await layout(page, 'answer');
    const loading = await holdDocuments(page);
    const focus = () => page.evaluate(() => window.dispatchEvent(new Event('focus')));
    await click('智能问答');
    await loading.requested;
    assert.deepEqual(await layout(page, 'answer-pending'), answer);
    assert.ok(await page.locator('.answer').isVisible());
    const identity = page.waitForResponse('**/auth/me');
    await focus();
    await identity;
    await page.locator('#workspace').waitFor({state:'visible', timeout:3000});
    assert.deepEqual(await layout(page, 'focus-pending'), {...answer, composer:null});
    assert.doesNotMatch(await page.locator('#workspace').innerText(), /个人笔记|问题一|开头/);
    await page.route('**/libraries', route => route.fulfill({json:{libraries:[]}}),{times:1});
    const me = page.waitForResponse('**/auth/me');
    await focus();
    await me;
    loading.release();
    await page.getByRole('alert').filter({hasText:'权限已变更'}).waitFor({timeout:3000});
    assert.doesNotMatch(await page.locator('#workspace').textContent(), /个人笔记|问题一|开头/);
    await click('重试');
    await page.locator('.kb').waitFor({timeout:3500});
    await click('智能问答');
    assert.equal(await page.locator('textarea').count(),0);
    assert.equal(requests.filter(n=>n.endsWith('/stream')).length,1);
    assert.deepEqual(errors,[]);
  } else if (mode === 'interrupted') {
    const input = page.getByLabel('问题', {exact:true});
    await input.fill('问题一');
    await input.press('Enter');
    await page.getByText('开头和结尾', {exact:true}).first().waitFor({timeout:4000});
    assert.equal(requests.filter(url => url.endsWith('/stream')).length, 1);
    assert.equal(requests.filter(url => url.endsWith('/history/one')).length, 2);
    assert.ok(!requests.includes('/api/v1/documents'));
    assert.ok(!requests.includes('/api/v1/config/thresholds'));
    assert.doesNotMatch(await page.locator('body').innerText(), /Top-1/);
    await input.fill('未发送的草稿');
    await page.route('**/auth/me', r => r.fulfill({status:503}), {times:1});
    await page.evaluate(() => window.dispatchEvent(new Event('focus')));
    await page.waitForSelector('#retry');
    assert.equal(await input.isVisible(), false);
    await page.click('#retry');
    await input.waitFor();
    assert.equal(await input.inputValue(),'未发送的草稿');
    assert.ok(await page.getByText('开头和结尾', {exact:true}).first().isVisible());
  } else if (mode === 'cancel-check') {
    const input = page.getByLabel('问题', {exact:true});
    await input.fill('问题一');
    await input.press('Enter');
    const reads = () => requests.filter(n => n.endsWith('/history/one')).length;
    for (let i = 0; i < 60 && reads() < 3; ++i) await page.waitForTimeout(80);
    assert.equal(reads(), 3);
    const pending = page.waitForRequest('**/history/one');
    await page.getByRole('button', {name:'重新提问'}).click();
    await pending;
    await page.getByRole('button', {name:'停止接收'}).click();
    await page.waitForLoadState('networkidle');
    await page.waitForTimeout(150);
    assert.equal(requests.filter(n => n.endsWith('/stream')).length, 1, '停止核对后不得重新生成');
  } else if (mode === 'local') {
    assert.ok(requests.includes('/api/v1/documents'));
    assert.equal(await page.locator('[aria-label="问题"]').count(), 1);
  } else {
    assert.ok(requests.every(name => name.startsWith('/api/v1/auth/')));
    assert.equal(await page.locator('[aria-label="问题"]').count(), 0);
    assert.ok(await page.locator(mode ? '#login' : '#retry').isVisible());
  }
  console.log('PASS', mode || 'unavailable', requests);
  await page.close();
}

(async () => {
  const browser = await chromium.launch({executablePath:process.env.CHROME_PATH});
  try { for (const mode of ['scoped','cancel-check', 'interrupted', null, 'account', 'local']) await check(browser, mode); }
  finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
