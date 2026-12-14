// node docs/prototypes/check-library.cjs [sibling.html]
// Use NODE_PATH for Playwright, CHROME_PATH for a local Chrome, LIBRARY_SHOTS for optional PNGs.
'use strict';
const assert = require('node:assert/strict');
const { existsSync } = require('node:fs');
const { resolve } = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');
const file = pathToFileURL(resolve(__dirname, process.argv[2] || 'DeepBlue-Brain-library-v1.html')).href;
const shots = process.env.LIBRARY_SHOTS;
const chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe';

function controls(page) {
  const $ = selector => page.locator(selector);
  const button = key => $(`[data-a="${key}"]:visible`).last();
  const click = key => button(key).click();
  const scene = async key => { await click('demo'); await click(key); };
  const focused = async locator => assert.ok(await locator.evaluate(el => el === document.activeElement), `Focus lost on ${locator}`);
  const screenshot = async name => {
    if (!shots) return;
    await page.mouse.move(0, 0);
    await page.screenshot({path:resolve(shots, `library-${name}.png`), animations:'disabled'});
  };
  const fit = async () => {
    const issues = await page.evaluate(() => {
      const elements = document.querySelectorAll('html,main,.page,.container,.rail,.entry,.bar,.title,.tabs,.inspector,.paper,dialog,button,.inside,.scope,h1,h2,p');
      return [...elements].filter(el => el.clientWidth && el.scrollWidth > el.clientWidth + 1)
        .map(el => [el.tagName, el.className, el.scrollWidth, el.clientWidth]);
    });
    assert.deepEqual(issues, [], 'Horizontal clipping or overflow');
  };
  return { $, button, click, scene, focused, screenshot, fit };
}

async function directory(page, width, theme) {
  const { $, button, click, focused, screenshot, fit } = controls(page);
  await page.goto(file);
  // Negative control: V5 has a working catalogue but cannot bind a document selection.
  if (await $('[data-a="go:library"]').count() && !await $('.catalogue').count()) {
    if (!await $('.rail').isVisible()) await click('fold');
    await click('go:library');
  }
  const picks = $('.catalogue input[type=checkbox]');
  assert.ok(await picks.count() > 0, 'The catalogue has no per-document selection');
  assert.equal(page.url(), file);
  assert.match(await page.title(), /知识库.*v1/i);
  assert.equal(await $('vite-error-overlay,nextjs-portal').count(), 0);
  assert.equal(await $('h1').innerText(), '海洋科学');
  assert.equal(await picks.count(), 4);
  assert.equal(await $('.catalogue :checked').count(), 4);
  assert.equal(await $('.identity .brand').getAttribute('viewBox'), '0 0 48 48');
  const art = $('.catalogue canvas');
  const prints = () => art.evaluateAll(items => items.map(c => {
    const data = c.getContext('2d').getImageData(0,0,c.width,c.height).data;
    if (c.width !== 900 || c.height !== 380 || data.filter((v,i) => i%4 === 3 && v).length < 300000) return '';
    return c.toDataURL();
  }));
  const original = await prints();
  assert.ok(original.length === 4 && !original.includes('') && new Set(original).size === 4);
  await click('palette');
  await click('theme:'+theme);
  await focused(button('palette'));
  assert.equal(await $('html').getAttribute('data-look'), theme);
  assert.ok((await prints()).every((data,i) => data === original[i]), 'Theme changed the jacket');
  assert.ok(await $('main>.bar').evaluate(el => getComputedStyle(el).backgroundColor === getComputedStyle(document.body).backgroundColor));
  await fit();
  if ([320,390,981,1440].includes(width)) await screenshot(`${width}-${theme}`);
  const detail = $('.inspector');
  assert.equal(await detail.isVisible(), width > 980);
  if (width > 980) {
    const list = await $('.catalogue').boundingBox();
    assert.ok(list.x + list.width <= (await detail.boundingBox()).x);
  }
  await $('.jacket-action').first().press('Enter');
  assert.match(await $('dialog').innerText(), /海洋碳循环原理.pdf/);
  await fit();
  await page.keyboard.press('Escape');
  await focused($('.jacket-action').first());
  await click('clear');
  assert.equal(await $('.catalogue :checked').count(), 0);
  await picks.nth(1).press('Space');
  assert.equal(await $('.catalogue :checked').count(), 1);
  assert.ok(await $('#all').evaluate(el => el.indeterminate));
  const item = $('.read-doc').nth(1);
  if (width <= 520) await item.tap(); else await item.press('Enter');
  assert.match(await detail.innerText(), /物理海洋学讲义.pdf/);
  assert.match(await detail.innerText(), /第 56 页/);
  assert.equal(await $('.catalogue').isVisible(), width > 980);
  await fit();
  if (width === 390 && theme === 'pine') await screenshot('detail-phone');
  await click('backDocs');
  await focused(item);
  assert.ok(await picks.nth(1).isChecked());
  await click('ask');
  assert.match(await $('.scope').innerText(), /海洋科学[\s\S]*物理海洋学讲义.pdf[\s\S]*v2/);
  assert.doesNotMatch(await $('.scope').innerText(), /海洋碳循环原理|海洋生态学/);
  assert.ok(await button('send').isDisabled());
  await $('#q').fill('温度如何影响溶解度？');
  await click('strict');
  await click('palette');
  await $('#illustrated').uncheck();
  await page.keyboard.press('Escape');
  assert.equal(await $('#q').inputValue(), '温度如何影响溶解度？');
  assert.equal(await button('strict').getAttribute('aria-pressed'), 'true');
  await fit();
  await click('return');
  assert.equal(await $('.catalogue canvas:visible').count(), 0);
  assert.equal(await $('.catalogue .file-glyph:visible').count(), 4);
  assert.ok(await picks.nth(1).isChecked());
  await fit();
  if (width === 1440 && theme === 'pine') await screenshot('plain');
  await click('ask');
  assert.equal(await $('#q').inputValue(), '温度如何影响溶解度？');
  await click('return');
  await click('clear');
  await click('ask');
  assert.equal(await $('#q').inputValue(), '');
  assert.match(await $('.scope').innerText(), /未选文档/);
  assert.equal(await $('.scope li').count(), 0);
  await click('return');
  await $('#all').check();
  await click('ask');
  assert.equal(await $('.scope li').count(), 4);
  await fit();
  await click('return');
  if (width <= 780) {
    await click('fold');
    assert.ok(await $('main').evaluate(el => el.inert));
    await page.keyboard.press('Escape');
    await focused(button('fold'));
  }
}

async function membership(page, width) {
  const { $, button, click, scene, focused, screenshot, fit } = controls(page);
  await page.goto(file);
  await click('members');
  assert.equal(await $('.member').count(), 3);
  assert.equal(await $('.member select').count(), 2, 'Owner must be fixed');
  await fit();
  await screenshot('members-'+width);
  await click('add');
  await focused($('#username'));
  for (const [name, error] of [['lin',/自己|所有者/], ['chen',/已是成员/], ['unknown',/找不到|不存在/]]) {
    await $('#username').fill(name);
    await $('#username').press('Enter');
    assert.match(await $('dialog [role=alert]').innerText(), error);
    assert.equal(await $('#username').inputValue(), name);
    assert.equal(await $('.member').count(), 3);
  }
  await $('#username').fill('ann');
  await $('#role').selectOption('viewer');
  await fit();
  await click('save');
  const role = $('[aria-label="ann 的角色"]');
  assert.equal(await role.inputValue(), 'viewer');
  await role.selectOption('editor');
  await click('confirm');
  await scene('user:ann');
  assert.match(await $('.title').innerText(), /编辑者/);
  assert.equal(await button('members').count(), 0);
  await scene('user:lin');
  await click('members');
  await click('remove:ann');
  await page.keyboard.press('Escape');
  await focused(button('remove:ann'));
  assert.equal(await role.inputValue(), 'editor');
  await click('remove:ann');
  await click('confirm');
  assert.equal(await $('.member').count(), 3);
  await scene('user:ann');
  assert.doesNotMatch(await $('#app').innerText(), /海洋科学|海洋碳循环|物理海洋学/);
  assert.match(await $('main').innerText(), /暂无可用知识库|还没有知识库/);
  await fit();
  if (width === 390) await screenshot('no-library');
  await click('create');
  await focused($('#name'));
  for (const invalid of ['    ', '测'.repeat(81)]) {
    await $('#name').fill(invalid);
    await $('#name').press('Enter');
    assert.match(await $('dialog [role=alert]').innerText(), /名称|80/);
  }
  const longName = 'A'.repeat(76)+'<书页>';
  await $('#name').fill(' '+longName+' ');
  await click('save');
  assert.equal(await $('h1').innerText(), longName);
  assert.match(await $('main').innerText(), /所有者/);
  assert.match(await $('main').innerText(), /暂无已发布文档|还没有已发布/);
  await fit();
  await click('ask');
  assert.equal(await $('.scope li').count(), 0);
  await fit();
}

async function boundaries(page, width) {
  const { $, button, click, scene, screenshot, fit } = controls(page);
  const visible = selector => $(selector).waitFor({state:'visible'});
  await page.goto(file);
  await click('clear');
  await click('ask');
  await $('#q').fill('哪些资料可用？');
  await click('send');
  await visible('.answer');
  assert.match(await $('.answer').innerText(), /无文档依据|未选文档/);
  assert.equal(await $('.answer .source').count(), 0);
  await click('return');
  await $('.catalogue input').first().check();
  await click('ask');
  await $('#q').fill('只在甲库出现的问题');
  await click('send');
  await visible('.answer .source');
  assert.equal(await $('.answer .source').count(), 1);
  assert.match(await $('.answer').innerText(), /海洋碳循环原理.pdf.*v3/);
  assert.equal(await $('.body').first().evaluate(el => getComputedStyle(el).fontSize), '15px');
  await fit();
  await screenshot(`chat-${width}`);
  await click('return');
  await click('switch');
  await click('kb:coast');
  assert.match(await $('.title').innerText(), /海岸观测[\s\S]*阅读者/);
  await click('ask');
  assert.match(await $('.scope').innerText(), /海洋碳循环原理.pdf.*v1/);
  assert.doesNotMatch(await $('main').innerText(), /只在甲库出现|v3/);
  await click('return');
  await scene('user:yun');
  assert.match(await $('.title').innerText(), /阅读者/);
  assert.equal(await button('members').count(), 0);
  assert.equal(await $('.member').count(), 0);
  await click('ask');
  await $('#q').fill('撤权前的私有问题');
  await click('send');
  assert.ok(await $('[aria-busy=true]').count());
  await scene('revoke');
  await page.clock.fastForward(5000);
  assert.match(await $('main').innerText(), /已撤销/);
  assert.doesNotMatch(await $('#app').textContent(), /海洋科学|海洋碳循环|撤权前的私有问题/);
  assert.equal(await $('#app canvas[data-art="0"],.answer,#q,.catalogue,.member').count(), 0);
  await fit();
  if (width === 390) await screenshot('revoked');
  await click('home');
  assert.doesNotMatch(await $('#app').textContent(), /海洋科学/);
  await scene('user:lin');
  await scene('failure');
  assert.match(await $('main').innerText(), /加载失败|无法加载/);
  assert.equal(await $('.catalogue,.inspector').count(), 0);
  await fit();
  await click('retry');
  assert.ok(await $('[aria-busy=true]').count());
  await visible('.catalogue');
  await scene('uncertain');
  await click('create');
  await $('#name').fill('确认后再创建');
  await click('save');
  assert.match(await $('dialog').innerText(), /未确认|无法确认/);
  assert.equal(await $('#name').inputValue(), '确认后再创建');
  await fit();
  await click('refresh');
  assert.equal(await $('#name').inputValue(), '确认后再创建');
  await click('save');
  assert.equal(await $('h1').innerText(), '确认后再创建');
  assert.equal(await $('.rail [data-a^="kb:"]').filter({hasText:'确认后再创建'}).count(), 1);
  await scene('expired');
  assert.match(await $('main').innerText(), /重新登录/);
  assert.doesNotMatch(await $('#app').textContent(), /确认后再创建|海洋科学/);
  await fit();
  assert.deepEqual(await page.context().storageState(), {cookies:[],origins:[]});
}

async function main() {
  const browser = await chromium.launch({executablePath: process.env.CHROME_PATH || (existsSync(chrome) ? chrome : undefined)});
  const errors = [];
  try {
    console.log('Chromium',browser.version());
    for (const [width,height] of [[1440,900],[390,844],[320,568],[820,1040],[981,720],[1280,640],[1920,1080]]) {
      const page = await browser.newPage({viewport:{width,height},hasTouch:width <= 520,reducedMotion:'reduce',offline:true});
      page.setDefaultTimeout(4000);
      page.on('pageerror', e => errors.push(e.message));
      page.on('console', msg => { if (['warning','error'].includes(msg.type())) errors.push(msg.text()); });
      page.on('request', req => { if (req.url() !== file) errors.push(req.url()); });
      await page.clock.install();
      for (const theme of ['atlas','pine']) {
        await directory(page,width,theme);
        assert.deepEqual(errors, []);
        console.log('PASS catalogue, selection, return, art, layout',width,height,theme);
      }
      if ([320,390,1440].includes(width)) {
        await membership(page,width);
        await boundaries(page,width);
        assert.deepEqual(errors, []);
        console.log('PASS membership, access, failures, chat',width);
      }
      await page.close();
    }
  } finally {
    if (errors.length) console.error(errors);
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
