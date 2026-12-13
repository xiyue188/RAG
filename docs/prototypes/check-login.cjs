// Run with Playwright and an installed Chromium. Only synthetic credentials are used.
'use strict';
const assert = require('node:assert/strict');
const { chromium } = require('playwright');
const { resolve } = require('node:path');
const { pathToFileURL } = require('node:url');
const file = pathToFileURL(resolve(__dirname, process.argv[2] || 'DeepBlue-Brain-login-v1.html')).href;

async function check(page, theme) {
  await page.goto(file);
  const el = id => page.locator('#' + id);
  const click = id => el(id).click();
  const visible = id => el(id).waitFor({ state: 'visible' });
  const fit = async () => assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  assert.equal(await el('login').count(), 1, 'The sign-in form is missing');
  await click('palette');
  await click(theme);
  assert.equal(await page.locator('html').getAttribute('data-look'), theme);
  await fit();
  assert.ok(await el('print').evaluate(c => c.getContext('2d').getImageData(0,0,c.width,c.height).data.some(v => v)));
  await click('palette');
  await el('illustrated').uncheck();
  await page.keyboard.press('Escape');
  assert.ok(!await el('print').isVisible());
  await click('submit');
  assert.equal(await page.evaluate(() => document.activeElement.id), 'username');
  await page.keyboard.press('Tab');
  assert.equal(await page.evaluate(() => document.activeElement.id), 'help');
  await page.keyboard.press('Enter');
  await visible('helpBox');
  await page.keyboard.press('Escape');
  assert.equal(await page.evaluate(() => document.activeElement.id), 'help');
  await click('help');
  await click('trySample');
  assert.equal(await el('username').inputValue(), 'reader');
  assert.equal(await page.evaluate(() => document.activeElement.id), 'submit');
  await el('password').fill('');
  await click('submit');
  assert.equal(await page.evaluate(() => document.activeElement.id), 'password');
  await el('password').fill('incorrect');
  await click('reveal');
  assert.equal(await el('password').getAttribute('type'), 'text');
  await el('password').press('Enter');
  await visible('error');
  assert.match(await el('error').innerText(), /账号或密码/);
  assert.equal(await el('password').inputValue(), '');
  assert.equal(await el('password').getAttribute('type'), 'password');
  await click('sample');
  await click('offline');
  await click('submit');
  await visible('error');
  assert.match(await el('error').innerText(), /连接/);
  await fit();
  await click('offline');
  await click('submit');
  assert.ok(await el('submit').isDisabled());
  await page.keyboard.press('Enter');
  assert.equal(await el('login').getAttribute('aria-busy'), 'true');
  await visible('workspace');
  assert.equal(await el('password').inputValue(), '');
  await click('expire');
  await visible('login');
  assert.ok(!await el('workspace').isVisible());
  assert.match(await el('notice').textContent(), /过期/);
  await click('sample');
  await click('submit');
  await visible('workspace');
  await click('logout');
  await page.keyboard.press('Escape');
  assert.equal(await page.evaluate(() => document.activeElement.id),'logout');
  await click('offline');
  await click('logout');
  await click('confirm');
  await visible('retry');
  assert.ok(!await el('workspace').isVisible());
  await fit();
  await click('offline');
  await click('retry');
  await visible('login');
  assert.equal(await el('username').inputValue(), '');
  assert.equal(await el('password').inputValue(), '');
  assert.equal(page.url(), file);
  assert.deepEqual(await page.context().storageState(), {cookies:[],origins:[]});
}

async function main() {
  const browser = await chromium.launch({executablePath: process.env.CHROME_PATH || undefined});
  const issues = [];
  try {
    for (const [width,height] of [[320,568],[390,844],[820,1040],[1440,900]]) {
      const page = await browser.newPage({viewport:{width,height}, reducedMotion:'reduce'});
      page.setDefaultTimeout(3500);
      page.on('pageerror', e => issues.push(e.message));
      page.on('console', m => { if (m.type() === 'error') issues.push(m.text()); });
      await page.route(/^https?:/, route => { issues.push('External request'); return route.abort(); });
      for (const theme of ['atlas','pine']) {
        await check(page, theme);
        assert.deepEqual(issues, []);
        console.log('PASS', width, height, theme);
      }
      await page.close();
    }
  } finally { await browser.close(); }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
