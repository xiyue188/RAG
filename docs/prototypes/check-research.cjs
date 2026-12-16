// node docs/prototypes/check-research.cjs [optional screenshot directory]
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const {existsSync} = require('node:fs');
const {resolve} = require('node:path');
const {pathToFileURL} = require('node:url');
const url = pathToFileURL(resolve(__dirname, 'DeepBlue-Brain-research-v1.html')).href;
const chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
async function verify(browser, width, height) {
  const page = await browser.newPage({viewport:{width,height}, offline:true, hasTouch:width<981});
  const errors = [];
  page.setDefaultTimeout(3000);
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => { if (['error','warning'].includes(m.type())) errors.push(m.text()); });
  page.on('request', r => { if (r.url() !== url) errors.push(r.url()); });
  await page.goto(url);
  assert.equal(page.url(), url);
  assert.match(await page.title(), /证据研究/);
  const button = name => page.getByRole('button',{name, exact:true});
  const fit = async () => assert.deepEqual(await page.evaluate(() =>
    [...document.querySelectorAll('html,main,aside,dialog,h1,button,article')].filter(el => el.clientWidth &&
      el.scrollWidth > el.clientWidth + 1).map(el => el.tagName + el.id)), []);
  await page.getByRole('heading', {name:'每月网络补贴是多少？'}).waitFor();
  await fit();
  if (process.argv[2]) await page.screenshot({path:resolve(process.argv[2],`research-${width}.png`)});
  await button('查看引用 2').click();
  assert.equal(await page.locator('aside mark').innerText(), '南区网络补贴每月 150 元。');
  if(width <= 980) await button('返回研究').click();
  else await button('阅读').click();
  assert.ok(await page.locator('aside').isHidden());
  await button('分析').click();
  await page.getByText('核对版本', {exact:false}).first().waitFor();
  await fit();
  await page.keyboard.press('Escape');
  if(width <= 780) await button('研究记录').click();
  await button('切换外观').click();
  await button('松墨绿').click();
  assert.equal(await button('松墨绿').getAttribute('aria-pressed'), 'true');
  await button('手绘').click();
  assert.ok(await page.locator('body.pine.plain').count());
  await button('关闭').click();
  if(width <= 780) await page.keyboard.press('Escape');
  await button('北区').press('Enter');
  await button('取消研究').click();
  await page.getByText('已取消',{exact:true}).first().waitFor();
  await button('重新研究').click();
  await page.getByText('研究完成',{exact:true}).first().waitFor();
  await fit();
  if(width <= 780) await button('研究记录').click();
  await button('借阅期限和续借次数').click();
  await button('重新研究').click();
  await page.getByText('研究完成',{exact:true}).first().waitFor();
  if(width <= 780) await button('研究记录').click();
  await button('已失效的研究').click();
  assert.ok(!(await page.locator('body').innerText()).includes('远程办公细则'));
  if(width <= 780) await button('研究记录').click();
  await button('设备保修期有多久？').click();
  await page.getByText('证据不足',{exact:true}).waitFor();
  assert.ok(await page.locator('aside').isHidden());
  if(width <= 780) await button('研究记录').click();
  await button('新建研究').click();
  await fit();
  await button('开始研究').click();
  await page.getByText('待补充',{exact:true}).waitFor();
  await fit();
  assert.deepEqual(errors, []);
  await page.close();
}
(async()=>{
  const browser = await chromium.launch({executablePath:process.env.CHROME_PATH || (existsSync(chrome)?chrome:undefined)});
  try { await Promise.all([[1440,900],[1024,768],[390,844],[320,640]].map(s=>verify(browser,...s))); }
  finally {await browser.close();}
  console.log('research V1: desktop, tablet and narrow layouts passed');
})().catch(err=>{console.error(err); process.exitCode=1;});
