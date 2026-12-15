// node docs/prototypes/check-member-confirmation.cjs [sibling.html]
'use strict';
const assert = require('node:assert/strict');
const { existsSync } = require('node:fs');
const { resolve } = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');
const url = pathToFileURL(resolve(__dirname, process.argv[2] || 'DeepBlue-Brain-member-confirmation-v1.html')).href;
const chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe';

async function run(browser) {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, hasTouch: true });
  page.setDefaultTimeout(3500);
  const faults = [];
  page.on('pageerror', err => faults.push(err.message));
  page.on('console', msg => { if (msg.type() === 'error') faults.push(msg.text()); });
  page.on('request', req => { if (req.url() !== url) faults.push(req.url()); });
  await page.addInitScript(() => {
    Object.defineProperty(navigator, 'clipboard', {value: {async writeText(text) {
      if (window.denyCopy) throw new Error('Unavailable');
      window.copied = text;
    }}});
  });
  const $ = selector => page.locator(selector);
  const action = key => $(`[data-a="${key}"]:visible`).last();
  const click = key => action(key).click();
  const scene = async key => { await click('demo'); await click(key); };
  const focus = async loc => assert.ok(await loc.evaluate(el => el === document.activeElement), String(loc));
  const escape = () => page.keyboard.press('Escape');
  const fit = async () => assert.deepEqual(await page.evaluate(() =>
    [...document.querySelectorAll('html,main,.rail,.page,.member,.grow,.bar,.title,dialog,.inside,button,textarea,code,.actions')]
      .filter(el => el.clientWidth && el.scrollWidth > el.clientWidth + 1)
      .map(el => [el.tagName, el.className, el.scrollWidth, el.clientWidth])), []);

  await page.goto(url);
  // The earlier knowledge library prototype accepts a login alone.
  if (!(await action('add').count())) await click('members');
  await click('add');
  const name = $('#username'), number = $('#account-id'), submit = $('dialog [type=submit]');
  assert.equal(await number.count(), 1, 'Missing account number on member form');
  assert.equal(page.url(), url);
  assert.match(await page.title(), /成员核验.*v1/i);
  assert.equal(await $('vite-error-overlay,nextjs-portal,datalist').count(), 0);
  await focus(name);
  await name.fill('lin.yu');
  assert.ok(await submit.isDisabled());
  await escape();
  await focus(action('add'));
  const count = () => $('.member').count();
  const initial = await count();
  assert.ok(initial > 0);
  await scene('guest');
  assert.equal(await count(), 0);
  assert.equal(await $('[data-a=add]').count(), 0);
  assert.equal(await $('#my-name').innerText(), 'lin.yu');
  const id = await $('#my-id').innerText();
  assert.match(id, /^[a-f0-9-]{36}$/);
  await page.evaluate(() => { window.denyCopy = true; });
  await click('copy');
  assert.equal(await page.evaluate(() => getSelection().toString()), id);
  await page.evaluate(() => { window.denyCopy = false; });
  await click('copy');
  assert.equal(await page.evaluate(() => window.copied), id);
  await escape();
  await scene('owner');
  await click('account');
  const ownerId = await $('#my-id').innerText();
  const ownerName = await $('#my-name').innerText();
  await escape();
  assert.ok(!(await $('body').innerText()).includes(id));
  console.log('PASS file, owner gate, copy and manual selection');

  const fill = async (login, uuid = id) => { await name.fill(login); await number.fill(uuid); };
  const alert = $('dialog [role=alert]');
  const send = async () => {
    await submit.click();
    await $('dialog form[aria-busy=true]').waitFor({state:'hidden'});
  };
  const row = $('.member').filter({hasText:'lin.yu'});
  await click('add');
  assert.equal(await $('#role').inputValue(), 'viewer');
  for (const [login, uuid] of [['lin.yu2', id], ['unknown', id], ['lin.yu', ownerId], ['lin.yu', id.slice(0,8)]]) {
    await fill(login, uuid);
    await send();
    assert.equal(await alert.innerText(), '登录名与账号编号不匹配。');
    assert.equal(await number.inputValue(), uuid);
    assert.equal(await count(), initial);
  }
  await fill(ownerName,ownerId);
  await send();
  assert.match(await alert.innerText(), /已是所有者/);
  assert.equal(await count(), initial);
  await fill(' LIN.YU ');
  const geometry = () => page.evaluate(() => ['.rail .user','main','dialog','dialog [type=submit]'].map(selector => {
    const {x,y,width,height} = document.querySelector(selector).getBoundingClientRect();
    return [selector,x,y,width,height];
  }));
  const before = await geometry();
  await submit.click();
  assert.ok(await submit.isDisabled());
  assert.deepEqual(await geometry(), before, 'Layout changed while checking');
  await $('dialog').waitFor({state:'hidden'});
  assert.equal(await count(), initial+1);
  assert.equal(await row.locator('select').inputValue(), 'viewer');
  assert.ok(!(await $('body').innerText()).includes(id));
  assert.ok(await $('#notice').isVisible());
  await click('add');
  assert.ok(await $('#notice').isHidden(), 'Prior receipt still visible during a new operation');
  await fill('lin.yu');
  await $('#role').selectOption('editor');
  await send();
  assert.match(await alert.innerText(), /已是成员/);
  assert.equal(await row.locator('select').inputValue(), 'viewer');
  await escape();
  console.log('PASS mismatch, draft, exact normalized match, pending, duplicate');

  const grantId = loc => loc.locator('select').getAttribute('data-grant');
  const first = await grantId(row);
  await row.locator('select').selectOption('editor');
  await click('confirm');
  assert.equal(await grantId(row), first);
  assert.equal(await row.locator('select').inputValue(), 'editor');
  await scene('guest');
  assert.equal(await $('#my-id').innerText(), id);
  await escape();
  assert.equal(await count(), 0);
  assert.equal(await $('[data-a=members],[data-a=add]').count(), 0);
  assert.match(await $('main').innerText(), /编辑者/);
  await scene('owner');
  await click('remove:'+first);
  await click('confirm');
  assert.equal(await count(), initial);
  const original = $('.member').nth(1);
  const prior = await grantId(original);
  await scene('rejoin');
  await click('confirm');
  assert.match(await alert.innerText(), /授权已变更/);
  await escape();
  assert.equal(await count(), initial);
  assert.notEqual(await grantId(original), prior);
  await focus(action('add'));
  console.log('PASS role retains grant, non-owner, stale removal rejected');

  await scene('rename');
  assert.equal(await $('#my-id').innerText(), id);
  assert.equal(await $('#my-name').innerText(), 'yu.lin');
  await escape();
  await scene('owner');
  await scene('unknown');
  await fill('lin.yu');
  await send();
  assert.match(await alert.innerText(), /不匹配/);
  await fill('yu.lin');
  await send();
  assert.match(await $('main [role=alert]').innerText(), /未确认/);
  assert.ok(await action('add').isDisabled());
  assert.equal(await count(), 0);
  await click('refresh');
  assert.equal(await count(), initial+1);
  assert.notEqual(await grantId($('.member').filter({hasText:'yu.lin'})), first);
  assert.equal(await $('#notice').innerText(), '已刷新成员列表');
  await scene('denied');
  assert.match(await $('main').innerText(), /无权/);
  assert.equal(await count(), 0);
  assert.equal(await $('[data-a=add]').count(), 0);
  console.log('PASS reused login, new grant, unknown receipt, read-back, loss of access');

  await page.reload();
  assert.equal(await count(), initial);
  const widths = [1440,1100,981,980,780,390,320];
  for (const width of widths) {
    await page.setViewportSize({width, height: width===320 ? 568 : 820});
    const theme = width%2 || width===320 || width===1100 ? 'pine' : 'atlas';
    await click('palette');
    await click('theme:'+theme);
    assert.equal(await $('html').getAttribute('data-look'),theme);
    assert.equal(await $('.inspector').isVisible(),width>980);
    await fit();
    if(width<=780) await action('open').tap();
    assert.equal(await $('.brand').getAttribute('viewBox'),'0 0 48 48');
    assert.ok(await $('.railprint canvas').evaluate(c=>c.getContext('2d').getImageData(0,0,c.width,c.height).data.some(x=>x)));
    await click('account');
    await fit();
    assert.notEqual(await $('#my-id').innerText(), id);
    await escape();
    await focus(action('account'));
    if(width<=780) { await escape(); await focus(action('open')); }
    await action('add').press('Enter');
    await name.fill('x'.repeat(64));
    await page.keyboard.press('Tab');
    await focus(number);
    await number.fill(id);
    assert.ok(await number.evaluate(el=>el.scrollHeight<=el.clientHeight+1),'Clipped ID at '+width);
    await fit();
    await escape();
    await focus(action('add'));
  }
  await click('palette');
  await $('#illustrated').uncheck();
  await escape();
  await focus(action('palette'));
  assert.equal(await $('#app canvas').count(),0);
  await action('add').tap();
  await fill('lin.yu');
  await send();
  assert.equal(await count(), initial+1);
  await action('add').tap();
  await fill('lin.yu');
  await send();
  assert.match(await alert.innerText(), /已是成员/);
  assert.ok(await $('#notice').isHidden());
  await fit();
  assert.deepEqual(faults,[]);
  console.log('PASS '+widths.join('/')+' px, both themes, art off, keyboard, touch, no external requests or console errors');
  console.log('Chrome '+browser.version());
}

(async () => {
  const browser = await chromium.launch({executablePath:process.env.CHROME_PATH || (existsSync(chrome) ? chrome : undefined)});
  try { await run(browser); } finally { await browser.close(); }
})().catch(err => { console.error(err); process.exitCode = 1; });
