// From frontend-vue: node tests/login-view.mjs (Playwright + Chromium, optional CHROME_PATH).
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import vue from '@vitejs/plugin-vue';
import { build } from 'vite';

const { chromium } = createRequire(import.meta.url)('playwright');
const root = resolve(import.meta.dirname, '..');
const reference = pathToFileURL(resolve(root, '../docs/prototypes/DeepBlue-Brain-login-v1.html')).href;
const url = 'http://127.0.0.1/login-view';

// Compile with the real app stylesheet, without a dev server, dist files, or a backend.
async function bundle() {
  const { output } = await build({
    root, configFile: false, plugins: [vue()], logLevel: 'error',
    build: { write: false, rollupOptions: { input: resolve(root, 'tests/login-view-entry.js') } },
  });
  const css = output.find(asset => asset.fileName.endsWith('.css')).source;
  const js = output.find(asset => asset.isEntry).code;
  const html = `<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Login view</title><style>${css}</style>
    <body><div id="app"></div><script type="module" src="/login-view.js"></script></body></html>`;
  return { html, js };
}

async function artwork(page, originalTheme) {
  const png = await page.locator('#print').evaluate((canvas, theme) => {
    if (theme) {
      // Run V1's unmodified renderer once on a fresh print, just like the keyed Vue canvas.
      canvas = canvas.cloneNode(false);
      window.frontispiece(canvas, theme, true);
    }
    return canvas.toDataURL();
  }, originalTheme);
  return createHash('sha256').update(png).digest('hex');
}

function layout(page) {
  return page.evaluate(() => Object.fromEntries([
    '#logo', '#palette', '#print', '#heading', '.input', '#help', '#password', '#submit',
  ].map(selector => {
    const { x, y, width, height } = document.querySelector(selector).getBoundingClientRect();
    return [selector, [x, y, width, height]];
  })));
}

async function check(page, theme, original, expectedLayout) {
  await page.goto(url);
  await page.locator('#app > *').first().waitFor({ state: 'attached' });
  assert.equal(await page.locator('nav[aria-label="工作区"], #workspace, #private-content').count(), 0,
    'No workspace before identity is confirmed');
  assert.equal(await page.title(), 'Login view');
  assert.equal(await page.evaluate(() => window.fixture.mounts), 0);
  const state = (phase, props = {}) => page.evaluate(update => {
    Object.assign(window.fixture.state, { username: '', notice: '', error: '' }, update);
  }, { phase, ...props });
  const events = () => page.evaluate(() => window.fixture.events);
  const el = id => page.locator('#' + id);
  const click = id => el(id).click();
  const focused = id => page.waitForFunction(id => document.activeElement.id === id, id);
  const fit = () => page.evaluate(() => [...document.querySelectorAll('html, .tide, header, main, dialog[open]')]
    .every(node => node.scrollWidth <= node.clientWidth && node.getBoundingClientRect().right <= innerWidth));

  await state('unavailable', { error: '身份服务不可用，请重试。' });
  assert.match(await el('uncertain').innerText(), /身份服务不可用/);
  await click('retry');
  assert.deepEqual(await events(), [['retry']]);
  await state('login');
  assert.equal(await page.locator('#sample, #trySample, #offline, #expire, #workspace').count(), 0);
  const initial = await el('print').elementHandle();
  await click('palette');
  await click(theme);
  assert.equal(await initial.evaluate(canvas => canvas.isConnected), theme === 'atlas');
  assert.equal(await page.locator('.tide').getAttribute('data-look'), theme);
  assert.equal(await page.locator('html').getAttribute('data-look'), null);
  assert.equal(await artwork(page), original, 'The V1 plate must match pixel for pixel');
  assert.deepEqual(await layout(page), expectedLayout, 'V1 control positions and sizes');
  assert.ok(await fit());
  const selected = await el('print').elementHandle();
  await click('palette');
  await el('illustrated').uncheck();
  await click(theme);
  assert.ok(!await el('print').isVisible());
  await click('palette');
  await el('illustrated').check();
  await page.keyboard.press('Escape');
  assert.ok(await el('print').isVisible());
  assert.ok(await selected.evaluate(canvas => canvas.isConnected));
  assert.equal(await artwork(page), original);
  await click('submit');
  await focused('username');
  assert.equal(await el('username').getAttribute('aria-invalid'), 'true');
  await page.keyboard.press('Tab');
  await focused('help');
  await page.keyboard.press('Enter');
  assert.ok(await el('helpBox').isVisible());
  await page.keyboard.press('Escape');
  await focused('help');
  await el('username').fill(' reader ');
  await click('submit');
  await focused('password');
  await el('password').fill(' synthetic phrase ');
  await click('reveal');
  assert.equal(await el('password').getAttribute('type'), 'text');
  await el('password').press('Enter');
  await page.keyboard.press('Enter');
  assert.equal(await el('login').getAttribute('aria-busy'), 'true');
  assert.ok(await el('submit').isDisabled());
  assert.equal(await el('password').getAttribute('type'), 'password');
  assert.deepEqual(await events(), [['retry'], ['login', 'reader', true]]);
  await state('login', { error: '账号或密码有误，请重新输入。' });
  await focused('password');
  assert.match(await el('error').innerText(), /账号或密码/);
  assert.equal(await el('password').inputValue(), '');
  await el('password').fill(' synthetic phrase ');
  assert.ok(!await el('error').isVisible());
  await click('submit');
  assert.equal(await page.evaluate(() => window.fixture.mounts), 0);

  const name = 'reader'.repeat(10);
  await state('private', { username: name });
  assert.ok((await page.locator('header').innerText()).includes(name));
  assert.ok(await fit());
  assert.ok(await el('private-content').evaluate(node => {
    const { top, bottom } = node.getBoundingClientRect();
    return top === document.querySelector('header').getBoundingClientRect().bottom && bottom === innerHeight;
  }));
  assert.equal(await el('slot-button').evaluate(node => getComputedStyle(node).getPropertyValue('--blue').trim()),
    theme === 'atlas' ? '#195493' : '#145441');
  await click('logout');
  await page.keyboard.press('Escape');
  await focused('logout');
  await el('draft').fill('reader private draft');
  await click('logout');
  await state('private', { username: 'student' });
  assert.equal(await el('draft').inputValue(), '');
  assert.ok(!await el('logoutBox').isVisible(), 'Drop the previous account confirmation');
  await click('logout');
  await click('confirm');
  assert.equal(await page.evaluate(() => window.fixture.state.phase), 'signing-out');
  assert.equal(await el('workspace').count(), 0);
  assert.ok(!(await page.locator('body').innerText()).includes('student'));
  await state('locked');
  assert.match(await el('uncertain').innerText(), /尚未确认退出/);
  assert.equal(await el('private-content').count(), 0);
  await focused('retry');
  await click('retry');
  assert.deepEqual((await events()).slice(2), [['login', 'reader', true], ['logout'], ['retry']]);
  await state('login', { notice: '已退出登录。' });
  assert.equal(await el('username').inputValue(), '');
  await state('private', { username: 'student' });
  await click('logout');
  await state('login', { notice: '登录已过期，请重新登录。' });
  await focused('username');
  assert.equal(await page.locator('dialog[open], #workspace').count(), 0);
  assert.match(await el('notice').innerText(), /过期/);
  assert.ok(await fit());
  assert.equal(page.url(), url);
  assert.deepEqual(await page.context().storageState(), { cookies: [], origins: [] });
}

async function main() {
  const { html, js } = await bundle();
  const software = process.argv.includes('--software');
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_PATH,
    args: software ? ['--disable-accelerated-2d-canvas'] : [],
  });
  const issues = [];
  try {
    const sample = await browser.newPage();
    await sample.route(/^https?:/, route => route.abort());
    await sample.goto(reference);
    const atlas = await artwork(sample);
    const pine = await artwork(sample, 'pine');
    // With a fixed rasterizer, also compare against V1's second read on the same canvas.
    if (software) {
      await sample.locator('#palette').click();
      await sample.locator('#pine').click();
      assert.equal(await artwork(sample), pine);
    }
    assert.notEqual(atlas, pine);
    for (const [width, height] of [[320, 568], [390, 844], [820, 1040], [1440, 900]]) {
      await sample.setViewportSize({ width, height });
      const expectedLayout = await layout(sample);
      const page = await browser.newPage({ viewport: { width, height }, reducedMotion: 'reduce' });
      page.setDefaultTimeout(3500);
      page.on('pageerror', e => issues.push(e.message));
      page.on('console', m => {
        if (['error', 'warning'].includes(m.type())) issues.push(m.text());
      });
      await page.route(/^https?:/, route => {
        if (route.request().url() === url) return route.fulfill({ contentType: 'text/html', body: html });
        if (route.request().url() === url + '.js') return route.fulfill({ contentType: 'text/javascript', body: js });
        issues.push('Unexpected request');
        return route.abort();
      });
      for (const theme of ['atlas', 'pine']) {
        await check(page, theme, theme === 'atlas' ? atlas : pine, expectedLayout).catch(error => {
          if (issues.length) console.error(issues);
          throw error;
        });
        assert.deepEqual(issues, []);
        console.log('PASS', width, height, theme);
      }
      await page.close();
    }
  } finally { await browser.close(); }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
