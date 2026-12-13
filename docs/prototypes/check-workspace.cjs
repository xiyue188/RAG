// Run with Node, Playwright and a locally installed Chromium browser. No application server.
'use strict';
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');

const target = process.argv[2] || 'DeepBlue-Brain-v5.html';
const file = pathToFileURL(path.resolve(__dirname, target)).href;
const action = (page, key) => page.locator('[data-a="' + key + '"]:visible').first().click();

async function navigate(page, key) {
  if (!await page.locator('.rail').isVisible()) await action(page, 'fold');
  await action(page, key);
}

async function checkPaper(page, selector) {
  const layers = await page.locator(selector).evaluate(root => {
    const style = el => getComputedStyle(el);
    const bar = style(document.querySelector('main>.bar'));
    const paper = style(document.body).backgroundColor;
    const visible = [];
    for (let el = root; el && el !== document.body; el = el.parentElement) {
      const { backgroundColor, backgroundImage } = style(el);
      if (backgroundColor !== 'rgba(0, 0, 0, 0)' && backgroundColor !== paper || backgroundImage !== 'none') {
        visible.push([el.className, backgroundColor, backgroundImage]);
      }
    }
    return { paper, bar: bar.backgroundColor, border: bar.borderBottomColor, visible };
  });
  assert.equal(layers.bar, layers.paper, 'Top bar and reading area must share one paper color');
  assert.deepEqual(layers.visible, [], 'A panel covers the shared paper behind ' + selector);
  if (selector === '.empty') assert.equal(layers.border, 'rgba(0, 0, 0, 0)');
}

async function check(page, theme) {
  await navigate(page, 'new');
  await action(page, 'palette');
  await action(page, 'theme:' + theme);
  await checkPaper(page, '.empty');
  const title = await page.evaluate(() => {
    const canvas = document.querySelector('.frontispiece canvas');
    const ctx = canvas.getContext('2d');
    const w = canvas.width, h = canvas.height;
    const pixels = ctx.getImageData(0, 0, w, h).data;
    let edge = 0, ink = 0;
    for (let i = 0; i < w * h; i++) {
      if (pixels[i * 4 + 3] < 20) continue;
      ink++;
      if (i % w === 0 || i % w === w - 1 || i < w || i >= w * (h - 1)) edge++;
    }
    return { theme: document.documentElement.dataset.look, edge, ink };
  });
  assert.equal(title.theme, theme);
  assert.equal(title.edge, 0, 'The title illustration touches the frame');
  assert.ok(title.ink > 0, 'Missing title illustration');
  await action(page, 'ask:0');
  await checkPaper(page, '.body');
  assert.equal(await page.locator('.body').evaluate(e => getComputedStyle(e).fontSize), '15px');
  await action(page, 'cite:0');
  const first = await page.locator('.folio mark').textContent();
  const art = page.locator('.cover-art canvas');
  const cover = await art.evaluate(c => c.toDataURL());
  await action(page, 'palette');
  await action(page, 'theme:' + (theme === 'atlas' ? 'pine' : 'atlas'));
  assert.ok(await art.evaluate(c => c.toDataURL()) === cover, 'Changing theme changed source art');
  assert.equal(await page.locator('.folio mark').textContent(), first);
  await navigate(page, 'go:library');
  const rows = await page.locator('.catalogue .entry').all();
  assert.ok(rows.length > 0);
  await checkPaper(page, '.catalogue');
  assert.ok(await rows[0].locator('.jacket-action canvas').evaluate(c => c.toDataURL()) === cover,
    'Catalogue and citation must use the same document art');
  for (const row of rows) {
    const name = await row.locator('.read-doc b').textContent();
    for (const [trigger, label] of [['.jacket-action', '#proof bdi'], ['.read-doc', '#dtitle']]) {
      const button = row.locator(trigger);
      await button.press('Enter');
      await page.locator('dialog[open]').waitFor();
      assert.equal(await page.locator(label).textContent(), name);
      await page.keyboard.press('Escape');
      await page.locator('dialog[open]').waitFor({ state: 'hidden' });
      assert.ok(await button.evaluate(e => e === document.activeElement), 'Lost focus after closing dialog');
    }
  }
  assert.ok(await page.locator('.page').evaluate(e => e.scrollWidth <= e.clientWidth + 1));
  await action(page, 'palette');
  await page.locator('#illustrated').uncheck();
  await page.keyboard.press('Escape');
  assert.equal(await page.locator('.catalogue .jacket-action:visible').count(), 0);
  assert.equal(await page.locator('.catalogue .file-glyph:visible').count(), rows.length);
}

async function main() {
  const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH || undefined });
  const problems = [];
  try {
    for (const [width, height] of [[320, 568], [390, 844], [820, 1040], [1440, 900]]) {
      const page = await browser.newPage({ viewport: { width, height }, reducedMotion: 'reduce' });
      page.setDefaultTimeout(4000);
      page.on('pageerror', e => problems.push(e.message));
      page.on('console', m => { if (m.type() === 'error') problems.push(m.text()); });
      await page.route(/^https?:/, route => {
        problems.push('Unexpected network request');
        return route.abort();
      });
      for (const theme of ['atlas', 'pine']) {
        await page.goto(file);
        await check(page, theme);
        assert.deepEqual(problems, []);
        console.log('PASS', width, height, theme);
      }
      await page.close();
    }
  } finally {
    await browser.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
