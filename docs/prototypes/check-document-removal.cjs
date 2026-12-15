// node docs/prototypes/check-document-removal.cjs [sibling.html]
// Set NODE_PATH for Playwright and CHROME_PATH for a local Chromium if needed.
'use strict';
const assert = require('node:assert/strict');
const {existsSync} = require('node:fs');
const {resolve, basename} = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright');

const name = process.argv[2] || 'DeepBlue-Brain-document-removal-v1.html';
assert.ok(name === basename(name) && name.endsWith('.html'));
const url = pathToFileURL(resolve(__dirname, name)).href;
const chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const carbon = '海洋碳循环原理.pdf';
const physics = '物理海洋学讲义.pdf';

async function fit(page, state) {
  const problems = await page.evaluate(() => {
    const nodes = document.querySelectorAll('html,main,.bar,.page,.container,.entry,.selection,.inspector,.paper,dialog[open],button,p,h1,h2,h3');
    return [...nodes].filter(el => {
      if (!el.clientWidth || el.closest('[hidden]')) return false;
      const box = el.getBoundingClientRect();
      return el.scrollWidth > el.clientWidth + 1 || (el.matches('dialog') &&
        (box.x < -1 || box.y < -1 || box.bottom > innerHeight + 1 || box.right > innerWidth + 1));
    }).map(el => [el.tagName, el.className, el.dataset.a, el.clientWidth, el.scrollWidth]);
  });
  assert.deepEqual(problems, [], `Overflow in ${state}`);
}

async function verify(browser, width, height, look) {
  const mobile = width <= 980;
  const page = await browser.newPage({viewport:{width,height}, hasTouch:mobile, offline:true, serviceWorkers:'block'});
  const errors = [];
  page.setDefaultTimeout(3000);
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => { if (['error','warning'].includes(m.type())) errors.push(m.text()); });
  page.on('request', r => { if (r.url() !== url) errors.push(r.url()); });
  const $ = sel => page.locator(sel);
  const action = key => $(`[data-a="${key}"]:visible`).first();
  const button = name => page.getByRole('button', {name, exact:true});
  const focused = async item => assert.ok(await item.evaluate(el => el === document.activeElement), `Focus lost on ${item}`);
  const esc = () => page.keyboard.press('Escape');
  const modal = $('dialog[open]');
  const request = async () => JSON.parse(await modal.locator('.scope').getAttribute('data-request'));
  const rows = $('.catalogue .entry');
  const paper = $('.inspector .paper');
  const read = async (id='carbon') => {
    const link = action('read:'+id);
    if (mobile) await link.tap(); else await link.press('Enter');
    assert.equal(await $('.catalogue').isVisible(), !mobile);
    await fit(page, 'detail');
  };
  const back = async () => { if (mobile) await action('backDocs').press('Enter'); };
  const setup = async (role, outcome='ok') => {
    await action('demo').click();
    await $('#role').selectOption(role);
    if (role === 'viewer') assert.ok(await $('#outcome').isDisabled());
    else await $('#outcome').selectOption(outcome);
    await fit(page, 'scenario');
    await button('应用').click();
  };
  const remove = button('从知识库移除');
  const confirm = button('确认移除');
  const result = text => page.getByText(text, {exact:false}).first().waitFor();
  const geometry = () => page.evaluate(() => ['main','.bar','.user'].map(s => {
    const {x,y,width,height} = document.querySelector(s).getBoundingClientRect();
    return [x,y,width,height];
  }));
  const operations = new Set();
  const submit = async () => {
    const before = await geometry();
    await confirm.press('Enter');
    await $('[aria-busy=true]').waitFor();
    const operation = await $('[aria-busy=true]').getAttribute('data-operation');
    assert.ok(operation && !operations.has(operation), `Confirmation reused operation ${operation}`);
    operations.add(operation);
    assert.deepEqual(await geometry(), before, 'Shell shifted during recheck');
    assert.equal(await confirm.count(), 0);
    assert.equal(await $('.paper,.catalogue,.jacket-action').count(), 0);
    await page.keyboard.press('Enter');
    await $('[aria-busy=true]').waitFor({state:'hidden'});
    assert.deepEqual(await geometry(), before, 'Shell shifted after recheck');
  };

  try {
    await page.goto(url);
    assert.equal(page.url(), url);
    assert.match(await page.title(), /DeepBlue Brain/);
    assert.ok(await rows.count() >= 2);
    if (look === 'pine') {
      await action('palette').click();
      await action('theme:pine').press('Enter');
      if (await modal.count()) await esc();
    }
    assert.equal(await $('html').getAttribute('data-look'), look);
    await fit(page, 'directory');
    if (width <= 780) {
      await button('打开侧栏').press('Enter');
      assert.ok(await $('main').evaluate(el => el.inert));
      await esc();
      await focused(button('打开侧栏'));
    }
    const cover = $('.catalogue canvas').first();
    assert.ok(await cover.evaluate(c => c.width===900 && c.height===380 &&
      c.getContext('2d').getImageData(400,200,40,40).data.some(value => value > 0 && value < 255)));
    const list = await rows.allInnerTexts();
    const initial = await geometry();
    await read();
    const preview = await paper.innerText();
    assert.ok(preview.includes(carbon) && preview.includes('v3'));
    await back();
    await action('clear').press('Enter');
    assert.equal(await $('.pick input:checked').count(), 0);
    assert.deepEqual(await rows.allInnerTexts(), list);
    if (mobile) await read();
    assert.equal(await paper.innerText(), preview, 'Clearing the scope discarded the preview');
    assert.equal(await $('#include').isChecked(), false);
    const missing = [];
    if (await remove.count() !== 1) missing.push('详情缺少「从知识库移除」');
    await back();
    if (await button('清除选择').count() !== 1) missing.push('选区仍为「'+await action('clear').innerText()+'」');
    assert.deepEqual(missing, [], '清除勾选保留了原文，但两个动作未分清');
    await focused(mobile ? action('read:carbon') : $('#all'));
    assert.match(await $('#count').innerText(), /不检索/);
    assert.ok(await button('清除选择').isDisabled());
    assert.equal(await $('.selection button').count(), 1);
    await action('ask').click();
    assert.deepEqual(await request(), {kb_id:'ocean',document_ids:[]});
    assert.match(await modal.innerText(), /通用知识/);
    assert.equal(await modal.locator('.scope li').count(), 0);
    await esc();
    await $('#all').press('Space');
    assert.equal(await $('.pick input:checked').count(), list.length);
    await button('进入问答').press('Enter');
    assert.deepEqual(await request(), {kb_id:'ocean'});
    assert.equal(await modal.locator('.scope li').count(), list.length);
    await esc();
    await $('.pick input').first().press('Space');
    assert.ok(await $('#all').evaluate(el => el.indeterminate));
    await read();
    await remove.press('Enter');
    await focused(button('取消'));
    for (const word of [carbon,'v3','海洋科学','所有成员','检索','底层文件','审计','暂不可访问']) {
      assert.ok((await modal.innerText()).includes(word), `Missing consequence or target: ${word}`);
    }
    assert.ok(!(await modal.innerText()).includes(physics));
    await fit(page, 'confirmation');
    await page.keyboard.press('Tab');
    await focused(confirm);
    await esc();
    await focused(remove);
    assert.equal(await paper.innerText(), preview);
    await remove.click();
    await submit();
    await result('已移除');
    assert.equal(await rows.count(), list.length - 1);
    assert.equal(await $('.pick input:checked').count(), list.length - 1);
    assert.ok(!(await $('.catalogue').innerText()).includes(carbon));
    await action('ask').click();
    assert.deepEqual(await request(), {kb_id:'ocean',document_ids:['physics','biology']});
    assert.equal(await modal.locator('.scope li').count(), list.length - 1);
    assert.ok(!(await modal.innerText()).includes(carbon));
    assert.match(await modal.innerText(), /暂不可访问/);
    await esc();
    assert.deepEqual(await geometry(), initial);

    await setup('viewer');
    await button('清除选择').click();
    await read('physics');
    assert.equal(await $('body').getByText('从知识库移除',{exact:true}).count(), 0);
    await action('preview').press('Enter');
    assert.ok((await modal.innerText()).includes(physics));
    await esc();
    await focused(action('preview'));
    await $('#include').press('Space');
    await back();
    assert.equal(await $('.pick input:checked').count(), 1);
    await action('palette').click();
    await $('#illustrated').press('Space');
    await esc();
    const paletteFocus = await action('palette').evaluate(el => el === document.activeElement);
    assert.equal(await $('main canvas:visible').count(), 0);
    await fit(page, 'plain');

    await setup('editor','conflict');
    await button('清除选择').click();
    await $('.pick input[value=physics]').press('Space');
    await read('physics');
    await remove.click();
    assert.match(await modal.innerText(), /v2/);
    await submit();
    await result('版本已变化');
    assert.equal(await confirm.count(), 0);
    assert.match(await paper.innerText(), /v3/);
    await remove.click();
    assert.match(await modal.innerText(), /v3/);
    await button('取消').click();
    await setup('editor','unknown');
    await read('physics');
    await remove.click();
    await submit();
    await result('移除结果未确认');
    const operation = await $('.message').getAttribute('data-operation');
    assert.ok(operation);
    assert.equal(await $('.paper,.catalogue').count(), 0);
    assert.equal(await remove.count(), 0);
    assert.equal(await action('ask').count(), 0);
    await fit(page, 'unknown');
    await button('核对结果').press('Enter');
    await result('正在核对结果');
    assert.equal(await $('.message').getAttribute('data-operation'),operation);
    assert.equal(await button('核对结果').count(), 0);
    await result('已移除');
    assert.equal(await $('.notice').getAttribute('data-operation'),operation);
    assert.equal(await rows.count(), list.length - 2);
    assert.equal(await $('.pick input:checked').count(), 0, 'Removing the only chosen document must keep an empty selection');
    assert.ok(!(await $('.catalogue').innerText()).includes(physics));

    const last = await $('.read-doc').last().getAttribute('data-a');
    await setup('editor','failed');
    await read(last.slice(5));
    const kept = await paper.innerText();
    await remove.click();
    await fit(page,'long name');
    await submit();
    await result('移除失败');
    assert.equal(await paper.innerText(), kept);
    await setup('editor','revoked');
    await read(last.slice(5));
    await remove.click();
    await submit();
    await result('访问权限已撤销');
    assert.equal(await $('.catalogue,.paper,.jacket-action,#include,dialog[open]').count(), 0);
    assert.doesNotMatch(await $('body').textContent(), /海洋科学|从知识库移除|\.pdf|\.docx/);
    await fit(page,'revoked');
    await action('demo').click();
    if (await button('应用').count() && await button('应用').isEnabled()) {
      await button('应用').click();
      await action('demo').click();
    }
    assert.deepEqual({paletteFocus, revokedRows:await rows.count()}, {paletteFocus:true,revokedRows:0});
    await button('重置示例').click();
    operations.clear();
    assert.deepEqual(await rows.allInnerTexts(), list);
    if (width === 320 || width === 1440) {
      for (let n=list.length; n>0; n--) {
        await $('.read-doc').first().press('Enter');
        await remove.click();
        await submit();
        assert.equal(await rows.count(), n-1);
      }
      await result('暂无已发布文档');
      assert.equal(await remove.count(), 0);
      await fit(page,'empty');
    }
    assert.equal(page.url(), url);
    assert.equal(await page.evaluate(() => localStorage.length + sessionStorage.length), 0);
    assert.deepEqual(errors, []);
    console.log(`PASS ${width}x${height} ${look}`);
  } finally { await page.close(); }
}

(async () => {
  const browser = await chromium.launch({executablePath:process.env.CHROME_PATH || (existsSync(chrome) ? chrome : undefined),
    args:['--disable-background-networking']});
  try {
    console.log(name, browser.version());
    for (const [w,h] of [[1440,900],[981,720],[980,720],[390,844],[320,568]]) {
      for (const look of ['atlas','pine']) await verify(browser,w,h,look);
    }
  } finally { await browser.close(); }
})().catch(err => { console.error(err); process.exitCode = 1; });
