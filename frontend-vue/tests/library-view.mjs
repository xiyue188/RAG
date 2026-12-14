// node tests/library-view.mjs (Playwright, optional CHROME_PATH and LIBRARY_SHOTS)
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import vue from '@vitejs/plugin-vue';
import { build, normalizePath } from 'vite';

const { chromium } = createRequire(import.meta.url)('playwright');
const root = resolve(import.meta.dirname, '..');
const reference = pathToFileURL(resolve(root, '../docs/prototypes/DeepBlue-Brain-library-v1.html')).href;
const url = 'http://127.0.0.1/library-view';
const chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const shots = process.env.LIBRARY_SHOTS;
const grant = '2a5abaf5-4148-40da-a503-3dc2e82bf69c';

// Render the real SFC with scoped tide styles. Only the parent and its service boundary are fixtures.
async function bundle() {
  const entry = normalizePath(resolve(root, 'tests/library-fixture.js'));
  const shell = normalizePath(resolve(root, 'tests/library-fixture.vue'));
  const fixture = {
    name: 'library-fixture', enforce: 'pre',
    resolveId(id) { if (id === entry || id === shell) return id; },
    load(id) {
      if (id === entry) return `import { createApp } from 'vue'; import '../src/style.css';
        import Shell from '${shell}'; createApp(Shell).mount('#app');`;
      if (id === shell) return `<script setup>
        import { reactive } from 'vue';
        import LibraryDirectory from '../src/components/LibraryDirectory.vue';
        import { useLibraries } from '../src/composables/useLibraries';
        const events = [];
        const view = reactive({ illustrated: true, look: 'atlas' });
        const lib = location.hash === '#service' ? useLibraries('alice', () => events.push(['invalid']), () => events.push(['reset'])) : reactive({
          libraries: [{ kb_id:'ocean', name:'海洋科学', role:'owner' }, { kb_id:'coast', name:'海岸观测', role:'viewer' }],
          current:null, documents:[], selected:undefined, members:[], busy:false, error:'', memberError:'', blocked:false,
          async refresh() { events.push(['refresh']); return true; },
          async select(id) { events.push(['select', id]); return true; },
          async create(name) { events.push(['create', name]); return true; },
          choose(ids) { lib.selected = ids; events.push(['choose', ids]); },
          leave() { events.push(['leave']); },
          async loadMembers() { events.push(['loadMembers']); return true; },
          async saveMember(...args) { events.push(['saveMember', ...args]); return true; },
          async removeMember(id) { events.push(['removeMember', id]); return true; },
        });
        function ask() { events.push(['ask', lib.selected]); }
        window.fixture = { lib, view, events };
      </script>
      <template><div class="tide compact" :data-look="view.look">
        <div id="frame"><LibraryDirectory :lib="lib" :illustrated="view.illustrated" @ask="ask" /></div>
      </div></template><style scoped src="../src/styles/tide.css"></style>`;
    },
  };
  const { output } = await build({ root, configFile: false, plugins: [fixture, vue()], logLevel: 'error',
    build: { write: false, rollupOptions: { input: entry } } });
  const css = output.find(asset => asset.fileName.endsWith('.css')).source;
  const js = output.find(asset => asset.isEntry).code;
  return { js, html: `<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Library view</title>
    <style>${css} #frame {height:100%; min-height:0}</style><body><div id="app"></div>
    <script type="module" src="/library-view.js"></script></body></html>` };
}

const docs = ['海洋碳循环原理.pdf', '物理海洋学讲义.pdf', '海洋生态学笔记.docx', '近岸观测手册.pdf']
  .map((filename, i) => ({ document_id: 'doc-' + i, filename, version_id: 'ver-' + i, chunk_count: i * 7 + 1 }));
const members = [{ member_id: null, username: 'owner', role: 'owner' },
  { member_id: 'grant-1', username: 'chen', role: 'editor' }];
const update = (page, data) => page.evaluate(data => { Object.assign(window.fixture.lib, data); }, data);
const events = page => page.evaluate(() => window.fixture.events.splice(0));
const button = (page, name) => page.getByRole('button', { name, exact: true });
const focused = async item => assert.ok(await item.evaluate(el => el === document.activeElement), `Focus lost on ${item}`);
async function fit(page) {
  assert.deepEqual(await page.evaluate(() => [...document.querySelectorAll(
    'html,#frame,.page,.container,.entry,.title,.tabs,.inspector,.paper,dialog,button,.inside,h1,p')]
    .filter(el => el.clientWidth && el.scrollWidth > el.clientWidth + 1)
    .map(el => [el.tagName, el.className, el.scrollWidth, el.clientWidth])), []);
}

async function snapshot(page, name) {
  if (shots) await page.screenshot({path:resolve(shots, `library-${name}.png`), animations:'disabled'});
}

async function artworks(page) {
  const pngs = await page.locator('.catalogue canvas').evaluateAll(nodes => nodes.map(c => c.toDataURL()));
  return pngs.map(png => createHash('sha256').update(png).digest('hex')).sort();
}

async function directory(page, sample, width, look) {
  await page.goto(url);
  await page.locator('#frame > *').first().waitFor({state:'attached'});
  assert.equal(page.url(), url);
  assert.equal(await page.title(), 'Library view');
  assert.equal(await page.locator('vite-error-overlay').count(), 0);
  const bounds = await sample.locator('main .workspace').boundingBox();
  await page.evaluate(({ bounds, look }) => {
    window.fixture.view.look = look;
    Object.assign(document.getElementById('frame').style, {marginLeft: bounds.x+'px', marginTop: bounds.y+'px', height: bounds.height+'px'});
  }, { bounds, look });
  assert.deepEqual(await events(page), [], 'Mount must not refresh or select a library');
  const ocean = page.getByRole('button', { name:/海洋科学/ });
  assert.equal(await ocean.count(), 1, 'Personal mode needs an explicit library picker');
  await ocean.click();
  assert.deepEqual(await events(page), [['select','ocean']]);
  await page.evaluate(docs => {
    const { lib } = window.fixture;
    lib.current = lib.libraries[0]; lib.documents = docs;
  }, docs);
  const picks = page.locator('.catalogue input[type=checkbox]');
  const detail = page.getByLabel('文档详情', {exact:true});
  const read = page.locator('.read-doc').nth(1);
  assert.equal(await page.locator('.catalogue :checked').count(), 4);
  assert.equal(await detail.isVisible(), width > 980);
  const jacket = await page.locator('.catalogue .jacket-action').first().boundingBox();
  const original = await sample.locator('.catalogue .jacket-action').first().boundingBox();
  assert.ok(jacket.width <= 152 && Math.abs(jacket.width - original.width) < 1, `V1 jacket width ${original.width}, actual ${jacket.width}`);
  assert.deepEqual(await artworks(page), await artworks(sample), 'V1 jacket pixels');
  await fit(page);
  await snapshot(page, `${width}-${look}`);
  const cover = page.locator('.catalogue .jacket-action').first();
  await cover.press('Enter');
  assert.match(await page.getByRole('dialog').innerText(), /装饰封皮，不属于原文/);
  await page.keyboard.press('Escape');
  await focused(cover);
  await button(page, '清空').click();
  await button(page, '进入问答').click();
  assert.deepEqual(await events(page), [['choose',[]], ['ask',[]]]);
  await picks.nth(1).press('Space');
  const all = page.getByLabel('全选', {exact:true});
  assert.ok(await all.evaluate(el => el.indeterminate));
  if (width <= 520) await read.tap(); else await read.press('Enter');
  assert.match(await detail.innerText(), /ver-1/);
  assert.doesNotMatch(await detail.innerText(), /原文摘录|第 56 页/);
  assert.equal(await page.locator('.catalogue').isVisible(), width > 980);
  await fit(page);
  if (width === 390) await snapshot(page, `detail-${look}`);
  const include = page.getByLabel('用于本次问答');
  await include.uncheck();
  await include.check();
  await button(page, width > 980 ? '关闭文档详情' : '返回目录').click();
  await focused(read);
  assert.ok(await picks.nth(1).isChecked());
  await button(page, '进入问答').click();
  assert.deepEqual(await events(page), [['choose',['doc-1']],['choose',[]],['choose',['doc-1']],['ask',['doc-1']]]);
  await all.check();
  assert.equal(await page.evaluate(() => window.fixture.lib.selected), undefined);
  await page.evaluate(() => { window.fixture.view.illustrated = false; });
  assert.equal(await page.locator('canvas').count(), 0);
  await update(page, {documents:[docs[0], {...docs[1], filename:docs[0].filename}]});
  await picks.first().uncheck();
  assert.deepEqual(await page.evaluate(() => window.fixture.lib.selected), ['doc-1']);
  await fit(page);
}

async function forceClose(page) {
  await page.getByRole('dialog').evaluate(dialog => new Promise(resolve => {
    dialog.addEventListener('close', () => resolve(), {once:true});
    dialog.close();
  }));
  assert.equal(await page.locator('#frame dialog').count(), 0, 'External close must clear the corresponding Vue state');
}

async function boundaries(page, width) {
  const click = name => button(page,name).click();
  const modal = page.getByRole('dialog');
  const frame = page.locator('#frame');
  await events(page);
  await update(page, {members});
  await click('成员');
  assert.deepEqual(await events(page), [['loadMembers']]);
  assert.equal(await page.getByRole('combobox').count(), 1);
  await fit(page);
  const ownerLine = page.locator('.member').first();
  const username = await ownerLine.locator('b').boundingBox();
  const badge = await ownerLine.locator('small').boundingBox();
  assert.ok(username.x + username.width <= badge.x, 'Owner badge overlaps username');
  await snapshot(page, `members-${width}`);
  const role = page.getByLabel('chen 的角色');
  await role.selectOption('viewer');
  assert.equal(await role.inputValue(), 'editor');
  await page.keyboard.press('Escape');
  await focused(role);
  await role.selectOption('viewer');
  await click('确认更改');
  assert.deepEqual(await events(page), [['saveMember','chen','viewer','grant-1']]);
  await click('添加成员');
  await page.getByLabel('用户名', {exact:true}).fill('previous');
  await forceClose(page);
  await click('添加成员');
  assert.equal(await page.getByLabel('用户名', {exact:true}).inputValue(), '');
  await page.getByLabel('用户名', {exact:true}).fill('  lin  ');
  await page.getByLabel('库内角色').selectOption('editor');
  await click('添加');
  assert.deepEqual(await events(page), [['saveMember','lin','editor']]);
  await click('移除 chen');
  await update(page, {members:[members[0], {...members[1], member_id:'grant-2'}]});
  assert.ok(await button(page,'确认移除').isDisabled());
  assert.deepEqual(await events(page), [], 'Must not apply confirmation to a new grant');
  if (await modal.isVisible()) await page.keyboard.press('Escape');
  await click('移除 chen');
  await click('确认移除');
  assert.deepEqual(await events(page), [['removeMember','grant-2']]);
  await click('切换知识库');
  await forceClose(page);
  await click('切换知识库');
  await modal.getByRole('button', {name:/海岸观测/}).click();
  assert.deepEqual(await events(page), [['select','coast']]);
  await update(page, {current:{kb_id:'coast',name:'海岸观测',role:'viewer'},documents:[]});
  assert.equal(await button(page, '成员').count(), 0);
  assert.match(await frame.innerText(), /暂无已发布文档/);
  await click('我的权限');
  assert.match(await modal.innerText(), /阅读者 Viewer · 我/);
  assert.doesNotMatch(await frame.textContent(), /chen|海洋碳循环/);
  await update(page, {blocked:true, error:'访问权限已撤销'});
  assert.equal(await modal.count(), 0);
  assert.doesNotMatch(await frame.textContent(), /海岸观测|chen|海洋科学/);
  assert.match(await frame.innerText(), /撤销/);
  await snapshot(page, `blocked-${width}`);
  await update(page, {current:null, documents:docs, members, error:'暂时无法确认资料范围，请重试。'});
  await page.evaluate(() => {
    const {lib,events} = window.fixture;
    lib.refresh = async () => { events.push(['refresh']); return false; };
  });
  await click('重试');
  assert.deepEqual(await events(page), [['refresh']]);
  assert.equal(await page.evaluate(() => window.fixture.lib.blocked), true);
  assert.doesNotMatch(await frame.textContent(), /海岸观测|海洋科学|chen|海洋碳循环|进入问答/);
  await page.evaluate(() => {
    const {lib,events} = window.fixture;
    lib.leave = () => { events.push(['leave']); lib.blocked=false; lib.error=''; };
    lib.refresh = async () => {
      events.push(['refresh']);
      lib.libraries = [{kb_id:'other',name:'研究方法',role:'viewer'}];
      return true;
    };
  });
  for (const action of ['重试','返回知识库']) {
    await update(page, {blocked:true, error:action === '重试' ? '加载失败' : '访问权限已撤销'});
    await click(action);
    assert.deepEqual(await events(page), [['refresh']], `${action} must not silently switch to personal questions`);
    assert.equal(await page.evaluate(() => window.fixture.lib.blocked), true);
    assert.match(await frame.innerText(), /研究方法/);
    assert.doesNotMatch(await frame.textContent(), /海岸观测|海洋科学|chen|海洋碳循环|进入问答/);
    if (action === '重试') {
      await page.getByRole('button', {name:/研究方法/}).click();
      assert.deepEqual(await events(page), [['select','other']]);
      await update(page,{blocked:false,error:''});
    } else {
      await click('不使用知识库');
      assert.deepEqual(await events(page), [['leave']]);
    }
  }
  await update(page, {libraries:[], busy:true, error:''});
  assert.match(await frame.innerText(), /正在加载知识库/);
  await update(page, {busy:false, blocked:false});
  assert.match(await frame.innerText(), /还没有知识库/);
  await page.evaluate(() => { window.fixture.view.illustrated=true; });
  assert.equal(await page.locator('.frontispiece canvas:visible').count(), 1);
  await click('新建知识库');
  const input = page.getByLabel('知识库名称', {exact:true});
  await focused(input);
  await input.fill('新'.repeat(81));
  await click('创建');
  assert.match(await modal.innerText(), /80/);
  assert.deepEqual(await events(page), []);
  await page.evaluate(() => {
    const {lib} = window.fixture;
    lib.create = async () => { lib.error = '写入结果未确认，请先刷新核对。'; return false; };
  });
  await input.fill('海洋笔记');
  await input.press('Enter');
  assert.match(await modal.innerText(), /未确认/);
  assert.equal(await input.inputValue(), '海洋笔记');
  await fit(page);
  await click('刷新核对');
  assert.deepEqual(await events(page), [['refresh']]);
  await page.keyboard.press('Escape');
  await update(page,{error:'',current:{kb_id:'a',name:'长'.repeat(80),role:'editor'},documents:[{
    ...docs[0],filename:'a'.repeat(200)+'.pdf',version_id:'e'.repeat(36),
  }]});
  await fit(page);
  assert.equal(await button(page,'成员').count(), 0);
  assert.deepEqual(await page.context().storageState(), {cookies:[],origins:[]});
}

async function service(page) {
  const kb = {kb_id:'new', name:'新库', role:'owner'};
  const member = {...members[1], member_id:grant};
  const requests = [];
  const responses = [
    ['GET', '', 200, {libraries:[]}],
    ['POST', '', 201, kb],
    ['GET', '/new/documents', 200, {documents:docs}],
    ['GET', '/new/members', 200, {members:[members[0],member]}],
    ['DELETE', '/new/members/'+grant, 409],
    ['GET', '/new/members', 200, {members:[members[0],member]}],
    ['DELETE', '/new/members/'+grant, 204],
    ['GET', '', 200, {libraries:[]}],
    ['GET', '', 200, {libraries:[]}],
  ];
  await page.route('**/api/v1/libraries**', route => {
    const req = route.request();
    const expected = responses[requests.length];
    requests.push([req.method(), new URL(req.url()).pathname, req.postDataJSON()]);
    if (!expected) return route.abort();
    return route.fulfill({status:expected[2], json:expected[3]});
  });
  // A hash-only navigation would keep the previous test's Vue instance alive.
  await page.goto('about:blank');
  await page.goto(url+'#service');
  assert.equal(await page.evaluate(() => window.fixture.lib.refresh()), true);
  assert.equal(requests.length, 1);
  await button(page,'新建知识库').click();
  await page.getByLabel('知识库名称').fill(' 新库 ');
  await button(page,'创建').click();
  await page.getByRole('heading', {name:'新库'}).waitFor();
  await focused(button(page,'切换知识库'));
  await button(page,'成员').click();
  await button(page,'移除 chen').click();
  await button(page,'确认移除').click();
  await page.getByRole('dialog').getByText(/操作冲突/).waitFor();
  await button(page,'确认移除').click();
  await page.getByRole('dialog').waitFor({state:'detached'});
  assert.equal(await button(page,'移除 chen').count(), 0);
  await button(page,'文档').click();
  await page.locator('.catalogue .jacket-action').first().click();
  await page.evaluate(() => window.fixture.lib.refresh());
  assert.doesNotMatch(await page.locator('#frame').textContent(), /海洋碳循环|新库|chen/);
  assert.equal(await page.locator('dialog,canvas').count(), 0);
  await button(page,'返回知识库').click();
  await button(page,'不使用知识库').waitFor();
  assert.equal(await page.evaluate(() => window.fixture.lib.blocked), true);
  await button(page,'不使用知识库').click();
  assert.equal(await page.evaluate(() => window.fixture.lib.blocked), false);
  assert.deepEqual(requests, responses.map(([method,path]) => [method, '/api/v1/libraries'+path, method==='POST' ? {name:'新库'} : null]));
}

async function main() {
  const { html, js } = await bundle();
  const browser = await chromium.launch({executablePath:process.env.CHROME_PATH || (existsSync(chrome) ? chrome : undefined),
    args:['--disable-accelerated-2d-canvas']});
  const issues = [];
  try {
    console.log('Chromium', browser.version());
    for (const [width, height] of [[1440,900],[390,844],[320,568],[820,1040],[981,720],[1280,640],[1920,1080]]) {
      const viewport = {width,height};
      const sample = await browser.newPage({viewport, reducedMotion:'reduce'});
      await sample.goto(reference);
      const page = await browser.newPage({viewport, hasTouch:width <= 520, reducedMotion:'reduce'});
      page.setDefaultTimeout(4000);
      page.on('pageerror', e => issues.push(e.message));
      page.on('console', m => {
        if (m.location().url === `http://127.0.0.1/api/v1/libraries/new/members/${grant}` &&
            /^Failed to load resource: .*\b409\b/.test(m.text())) return;
        if (['error','warning'].includes(m.type())) issues.push(m.text());
      });
      await page.route(/^https?:/, route => {
        if (route.request().url() === url) return route.fulfill({ contentType:'text/html', body:html });
        if (route.request().url() === url+'.js') return route.fulfill({ contentType:'text/javascript', body:js });
        issues.push('Unexpected request');
        return route.abort();
      });
      for (const look of ['atlas','pine']) {
        await sample.locator('[data-a="palette"]').click();
        await sample.locator(`[data-a="theme:${look}"]`).click();
        await snapshot(sample, `v1-${width}-${look}`);
        await directory(page, sample, width, look);
        assert.deepEqual(issues, []);
        console.log('PASS directory, selection, return, jackets, layout', width, height, look);
      }
      if ([320,390,1440].includes(width)) {
        await boundaries(page, width);
        assert.deepEqual(issues, []);
        console.log('PASS members, switch, permissions, retry, creation', width);
      }
      if (width === 1440) {
        await service(page);
        assert.deepEqual(issues, []);
        console.log('PASS useLibraries HTTP contract, conflict and revocation');
      }
      await page.close();
      await sample.close();
    }
  } finally {
    if (issues.length) console.error(issues);
    await browser.close();
  }
}

await main();
