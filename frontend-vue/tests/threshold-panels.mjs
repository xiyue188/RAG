// Run with Node, Playwright and a local Chromium (optional CHROME_PATH).
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { after, test } from 'node:test';
import vue from '@vitejs/plugin-vue';
import { build } from 'vite';

const { chromium } = createRequire(import.meta.url)('playwright');
const root = resolve(import.meta.dirname, '..');
const { output } = await build({
  root, configFile: false, envFile: false, logLevel: 'error', plugins: [vue()],
  resolve: { alias: { '@': resolve(root, 'src') } },
  build: { write: false, rollupOptions: { input: resolve(root, 'tests/threshold-panels-entry.js') } },
});
const script = output.find(asset => asset.isEntry).code;
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH });
after(() => browser.close());

async function panels(t, fixture) {
  // A fresh page per case keeps the shared threshold cache cold.
  const page = await browser.newPage();
  t.after(() => page.close());
  page.setDefaultTimeout(3500);
  await page.setContent('<div id=app></div>');
  await page.evaluate(options => {
    window.fixture = options;
    window.requests = [];
    window.fetch = async url => {
      window.requests.push(url);
      return Response.json({ retrieval_min: 0.2, answerable_min: 0.5 });
    };
  }, fixture);
  await page.addScriptTag({ type: 'module', content: script });
  await page.getByRole('button', { name: '追踪摘要' }).click();
  await page.getByText('trace-1', { exact: true }).waitFor();
  return page;
}

test('private panels never request thresholds', async t => {
  const page = await panels(t, { privateChat: true, score: 0 });
  assert.deepEqual(await page.evaluate(() => window.requests), []);
});

test('private panels keep the answer source and trace without retrieval metrics', async t => {
  const page = await panels(t, { privateChat: true, score: 0 });
  const text = await page.locator('#app').innerText();
  assert.match(text, /通用知识，未启用检索/);
  assert.doesNotMatch(text, /Top-1|相关性|余弦相似度|0%|引用|sample\.txt/);
  assert.equal(await page.locator('.citation-marker').count(), 0);
});

test('omitting privateChat keeps a real local zero and one shared request', async t => {
  const page = await panels(t, { score: 0 });
  assert.deepEqual(await page.evaluate(() => window.requests), ['/api/v1/config/thresholds']);
  assert.match(await page.locator('#app').innerText(), /Top-1 相关性/);
  assert.equal(await page.getByText('0%', { exact: true }).count(), 1);
  assert.equal(await page.getByText('(0%)', { exact: true }).count(), 1);
  assert.equal(await page.locator('dt').getByText('引用', { exact: true }).count(), 1);
});

test('both local panels use the server thresholds for the same score', async t => {
  const page = await panels(t, { privateChat: false, score: 0.6 });
  await page.locator('path[stroke-dasharray][stroke="#06b6d4"]').waitFor();
  assert.match(await page.getByText('(60%)', { exact: true }).getAttribute('class'), /text-neon-blue/);
  assert.equal(await page.locator('.citation-marker').count(), 1);
});
