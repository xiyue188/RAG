// node docs/prototypes/check-documents.cjs [sibling.html]
// Set NODE_PATH for Playwright and CHROME_PATH for a local Chromium if needed.
'use strict';
const assert = require('node:assert/strict');
const { existsSync } = require('node:fs');
const { resolve } = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');

const file = pathToFileURL(resolve(__dirname, process.argv[2] || 'DeepBlue-Brain-documents-v1.html')).href;
const chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const carbon = '海洋碳循环原理.pdf';
const field = '近岸观测手册.pdf';
const notes = '潮间带记录.md';

function controls(page) {
  const $ = selector => page.locator(selector);
  const button = key => $(`[data-a="${key}"]:visible`).last();
  const click = key => button(key).click();
  const modal = $('dialog[open]');
  const row = name => $('.catalogue [data-a^="read:"]').filter({hasText:name});
  const focused = async item => assert.ok(await item.evaluate(el => el === document.activeElement), `Focus lost on ${item}`);
  const version = async name => {
    const item = row(name);
    assert.equal(await item.count(), 1, `Expected one published document for ${name}`);
    const text = await item.innerText();
    const match = text.match(/\bv\d+\b/i);
    assert.ok(match, `Missing published version for ${name}: ${text}`);
    return match[0];
  };
  const fit = async state => {
    const issues = await page.evaluate(() => {
      const nodes = document.querySelectorAll('html,main,.page,.container,.rail,.entry,.bar,.title,.tabs,.inspector,.paper,.job,dialog[open],.inside,.actions,button,h1,h2,p');
      return [...nodes].filter(el => {
        if (!el.clientWidth || getComputedStyle(el).visibility === 'hidden') return false;
        const box = el.getBoundingClientRect();
        return el.scrollWidth > el.clientWidth + 1 || (el.matches('dialog[open]') &&
          (box.left < -1 || box.right > innerWidth + 1 || box.top < -1 || box.bottom > innerHeight + 1));
      }).map(el => [el.tagName, el.className, el.dataset.a, el.scrollWidth, el.clientWidth]);
    });
    assert.deepEqual(issues, [], `Clipping or overflow in ${state}`);
  };
  return { page, $, button, click, modal, row, focused, version, fit };
}

async function localFiles({page, $, button, modal, focused, fit}) {
  await button('upload').press('Enter');
  await modal.waitFor();
  await page.keyboard.press('Tab');
  assert.ok(await modal.evaluate(el => el.contains(document.activeElement)), 'Tab escaped the upload dialog');
  const files = modal.locator('#files[type=file]');
  assert.ok(await files.evaluate(el => el.multiple), 'Local selection must support multiple files');
  const names = ['潮位校核-2026.txt', '近岸观测站位与采样深度的长期变化及不同季节潮间带观测记录复核说明.md'];
  const marker = 'LOCAL_CONTENT_NOT_FOR_PREVIEW';
  await files.setInputFiles(names.map(name => ({name, mimeType:'text/plain', buffer:Buffer.from(marker)})));
  const text = await modal.innerText();
  for (const name of names) assert.ok(text.includes(name), `Missing local metadata for ${name}`);
  assert.ok(!text.includes(marker), 'Local file body appeared in the mockup');
  await fit('multiple local files');
  await page.keyboard.press('Escape');
  await modal.waitFor({state:'hidden'});
  await focused(button('upload'));
  for (const name of names) assert.ok(!(await $('.catalogue').innerText()).includes(name), 'Cancel published a file');
}

async function sample({button, click, modal, fit}, key, name, target) {
  if (key !== 'fixed') await click('upload');
  await modal.waitFor();
  await button(`sample:${key}`).press('Enter');
  assert.ok((await modal.innerText()).includes(name), `Missing selected file ${name}`);
  const confirm = modal.locator('input[data-replace]');
  await fit(`sample:${key}`);
  if (!target) {
    assert.equal(await confirm.count(), 0, 'New document incorrectly marked as a replacement');
    return;
  }
  assert.equal(await confirm.count(), 1, `Missing replacement confirmation for ${name}`);
  assert.ok((await modal.innerText()).includes(target), `Missing replacement target ${target}`);
  assert.equal(await confirm.isChecked(), false, 'Replacement consent must start unchecked');
  // Either a disabled button or inline validation can prevent submission.
  if (await button('commit').isEnabled()) {
    await click('commit');
    assert.ok(await modal.isVisible() && await confirm.isVisible(), 'Unconfirmed replacement was submitted');
    assert.equal(await confirm.isChecked(), false);
  }
  await confirm.press('Space');
  assert.ok(await confirm.isChecked(), 'Space did not confirm replacement');
}

async function submit({page, $, button, modal, fit}, name, status) {
  const commit = button('commit');
  assert.ok(await commit.isEnabled(), `Commit unavailable for ${name}`);
  await commit.click();
  // Only the newest task can satisfy this submission.
  const latest = $('.job:first-child').first();
  await latest.filter({hasText:name}).filter({hasText:status}).waitFor({state:'visible', timeout:4000});
  assert.equal(await modal.count(), 0, 'Submission did not close the dialog');
  assert.equal(await $('.catalogue').isVisible(), false, 'Expected processing records after commit');
  assert.equal(page.url(), file);
  await fit(`${name} ${status}`);
  return latest;
}

async function preview({page, $, button, click, focused, modal, fit}, width, expected) {
  const read = button('read:carbon');
  await read.scrollIntoViewIfNeeded();
  await read.focus();
  const top = await $('.page').evaluate(el => el.scrollTop);
  if (width <= 520) await read.tap(); else await read.press('Enter');
  const detail = $('.inspector');
  const text = await detail.innerText();
  assert.ok(text.includes(carbon) && text.includes(expected), 'Detail does not match the published version');
  assert.equal(await $('.catalogue').isVisible(), width > 980);
  if (width > 980) {
    const list = await $('.catalogue').boundingBox();
    assert.ok(list.x + list.width <= (await detail.boundingBox()).x + 1, 'Detail overlaps catalogue');
  }
  await fit('detail');
  await button('preview').press('Enter');
  const body = await modal.innerText();
  assert.ok(body.includes(carbon) && body.includes(expected), 'Preview opened a different version');
  assert.match(body, /页|段落|片段/, 'Missing preview location');
  await fit('text preview');
  await page.keyboard.press('Escape');
  await modal.waitFor({state:'hidden'});
  await focused(button('preview'));
  await click('backDocs');
  await focused(read);
  assert.ok(Math.abs(await $('.page').evaluate(el => el.scrollTop) - top) <= 1, 'Lost catalogue scroll position');
}

async function exercise(page, width, theme) {
  const ui = controls(page);
  const { $, button, click, row, version, fit } = ui;
  await page.goto(file);
  // Library V1 loads this catalogue without an upload action.
  assert.ok(await $('.catalogue').isVisible(), 'Expected a loaded library catalogue');
  assert.ok(await button('upload').isVisible(), 'Missing upload entry [data-a="upload"] in the library catalogue');
  assert.ok(await button('jobs').isVisible(), 'Missing processing records entry');
  await click('palette');
  await click(`theme:${theme}`);
  assert.equal(await $('html').getAttribute('data-look'), theme);
  await fit('catalogue');
  const original = await version(carbon);
  assert.equal(await version(field), 'v4');
  assert.equal(await row(notes).count(), 0);
  await preview(ui, width, original);
  await localFiles(ui);

  await sample(ui, 'new', notes);
  await submit(ui, notes, '已发布');
  await click('docs');
  await version(notes);
  await sample(ui, 'replace', carbon, original);
  await submit(ui, carbon, '已发布');
  await click('docs');
  const revised = await version(carbon);
  assert.notEqual(revised, original, 'Replacement did not publish a new version');

  await sample(ui, 'scan', field, 'v4');
  const failed = await submit(ui, field, '处理失败');
  const retry = failed.locator('[data-a^="retryJob:"]');
  const retryKey = await retry.getAttribute('data-a');
  assert.match(retryKey, /^retryJob:.+$/);
  await click('docs');
  assert.equal(await version(field), 'v4', 'Failed scan replaced or removed the active version');
  await click('jobs');
  await button(retryKey).press('Enter');
  await sample(ui, 'fixed', field, 'v4');
  await submit(ui, field, '已发布');
  const attempts = $('.job').filter({hasText:field});
  assert.ok(await attempts.count() >= 2, 'Retry overwrote the failed job');
  assert.ok(await attempts.filter({hasText:'处理失败'}).count() >= 1, 'Failed record lost after retry');
  await click('docs');
  const fixed = await version(field);
  assert.notEqual(fixed, 'v4', 'Corrected file did not become active');
  await fit('updated catalogue');

  await click('palette');
  await $('#illustrated').uncheck();
  await page.keyboard.press('Escape');
  assert.equal(await $('.catalogue canvas:visible').count(), 0);
  await click('demo');
  await click('user:yun');
  assert.match(await $('.title').innerText(), /阅读者/);
  assert.equal(await $('[data-a="upload"],[data-a="jobs"],[data-a^="retryJob:"],.job,#files').count(), 0,
    'Viewer retained write controls or private processing records');
  assert.equal(await version(field), fixed);
  assert.equal(await version(carbon), revised);
  await fit('viewer without illustrations');
  await preview(ui, width, revised);
  assert.deepEqual(await page.context().storageState(), {cookies:[], origins:[]});
}

async function failures(page) {
  const { $, button, click, version, modal } = controls(page);
  await page.reload();
  await click('jobs');
  assert.match(await $('.message').innerText(), /还没有处理记录/);
  await click('upload');
  await $('#files').setInputFiles([
    {name:'说明.ppt',mimeType:'application/octet-stream',buffer:Buffer.from('x')},
    {name:'空白.md',mimeType:'text/plain',buffer:Buffer.alloc(0)},
    {name:'手册.pdf',mimeType:'application/pdf',buffer:Buffer.alloc(10*1024*1024+1)},
  ]);
  const issues = await modal.innerText();
  for (const reason of ['不支持此格式','文件为空','文件过大']) assert.ok(issues.includes(reason));
  assert.ok(await button('commit').isDisabled());
  await page.keyboard.press('Escape');

  await click('demo');
  await click('uncertain');
  await click('upload');
  await click('sample:new');
  await click('sample:replace');
  assert.ok(await button('commit').isDisabled(), 'Mixed batch silently discarded an unresolved conflict');
  await $('input[data-replace]').check();
  await click('commit');
  await $('.job').filter({hasText:'结果未确认'}).nth(1).waitFor();
  assert.equal(await $('[data-a^="retryJob:"]').count(), 0);
  await click('docs');
  const current = await version(carbon);
  assert.notEqual(current,'v3');
  await version(notes);
  await click('jobs');
  for (let i=0; i<2; ++i) await $('[data-a^="checkJob:"]').first().click();
  assert.equal(await $('.job').count(),2);
  assert.equal(await $('.job').filter({hasText:'已发布'}).count(),2);
  await click('docs');
  assert.equal(await version(carbon),current,'Reading an existing receipt published another version');

  await click('demo');
  await click('user:chen');
  await click('jobs');
  assert.equal(await $('.job').count(),0,'Editor inherited private tasks');
  await click('upload');
  await click('sample:replace');
  await $('input[data-replace]').check();
  await click('commit');
  await click('demo');
  await click('revoke');
  await page.waitForTimeout(2000); // Allow the pending simulated publisher to finish after revocation.
  assert.doesNotMatch(await $('#app').innerText(),/海洋碳循环原理|潮间带记录|处理记录/);
  await click('demo');
  await click('user:lin');
  assert.equal(await version(carbon),current,'Revoked editor still published');
  await click('ask');
  assert.match(await $('.opening h1').innerText(),/想从资料中了解什么/);
  assert.equal(await $('.frontispiece canvas').count(),1);
  await click('return');
  await click('create');
  await $('#name').fill('空库演练');
  await click('save');
  assert.match(await $('.message').innerText(), /暂无已发布文档/);
  await click('upload');
  await click('sample:new');
  await click('commit');
  await $('.job').filter({hasText:'已发布'}).waitFor();
  await click('docs');
  assert.equal(await version(notes),'v1');
}

async function main() {
  const browser = await chromium.launch({executablePath:process.env.CHROME_PATH || (existsSync(chrome) ? chrome : undefined)});
  try {
    console.log('Chromium', browser.version(), file);
    for (const [width, height] of [[1440,900], [981,720], [390,844], [320,568]]) {
      for (const theme of ['atlas', 'pine']) {
        const page = await browser.newPage({viewport:{width,height}, hasTouch:width <= 520,
          reducedMotion:'reduce', offline:true, serviceWorkers:'block'});
        const errors = [];
        page.setDefaultTimeout(4000);
        page.on('pageerror', error => errors.push(error.message));
        page.on('console', msg => { if (['warning','error'].includes(msg.type())) errors.push(msg.text()); });
        page.context().on('request', req => { if (req.url() !== file) errors.push(req.url()); });
        page.on('websocket', socket => errors.push(socket.url()));
        try {
          await exercise(page, width, theme);
          if (width===1440 && theme==='atlas') await failures(page);
          assert.deepEqual(errors, [], 'Unexpected requests or runtime errors');
          console.log('PASS documents', width, height, theme);
        } catch (error) {
          console.error('FAIL documents', width, height, theme, errors);
          throw error;
        } finally { await page.close(); }
      }
    }
  } finally { await browser.close(); }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
