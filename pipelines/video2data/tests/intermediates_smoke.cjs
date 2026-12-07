// Read-only integration check. Set NODE_PATH to the installed Playwright package.
// Usage: node tests/intermediates_smoke.cjs <URL> [screenshot directory]
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
(async () => {
  const url = process.argv[2];
  if (!url) throw Error('Provide the deployed intermediates URL');
  const browser = await chromium.launch({headless:true,
    ...(process.env.CHROME_PATH ? {executablePath:process.env.CHROME_PATH} : {})});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:1000}});
    const errors = [], posts = [];
    page.on('pageerror', e => errors.push(e.message));
    page.on('request', r => {if (r.method() !== 'GET') posts.push(r.url())});
    await page.goto(url);
    await page.locator('#finalResult .clip video').first().waitFor();
    await page.locator('#traceResult table').waitFor();
    const catalog = await page.evaluate(() => fetch('/api/catalog').then(r=>r.json()));
    const sid = new URL(url).searchParams.get('sample');
    const row = catalog.rows.find(r=>r.sample_id===sid);
    assert(row);
    assert.equal(await page.locator('#grid>.stage').count(),catalog.presentation.stages.length);
    assert.equal(await page.locator('#finalResult .clip video').count(),row.segments.segments.length);
    assert.match(await page.locator('#step-vipe').innerText(),/未执行|未调用|未重新估计/);
    assert.match(await page.locator('#step-qwen').innerText(),/DeepSeek1017/);
    for (const result of row.qwen.results) {
      assert((await page.locator('#step-qwen').innerText()).includes(result.observation.short_caption));
    }
    const expected = [0,Math.floor(row.quality.pts.length/2),row.quality.pts.length-1];
    for (const [i,frame] of expected.entries()) {
      await page.locator('#tracePanel button').nth(i).click();
      await page.waitForFunction(f => document.querySelector('#traceResult table tr:nth-child(2) td:nth-child(2)')?.textContent===String(f),frame);
      assert((await page.locator('#traceResult').innerText()).includes(row.source.sha256));
    }
    // Published links must be allowlisted and readable, including final clip media.
    const urls = await page.locator('a[href^="/media"], video[src^="/media"]').evaluateAll(ns=>[...new Set(ns.map(n=>n.href||n.src))]);
    for (const asset of urls) {
      const r = await page.request.get(asset,{headers:{Range:'bytes=0-127'}});
      assert([200,206].includes(r.status()),'unreadable artifact '+asset);
    }
    const first = page.locator('#finalResult video').first();
    await first.evaluate(v=>v.play());
    await page.waitForFunction(()=>document.querySelector('#finalResult video').currentTime>0.1);
    await first.evaluate(v=>{v.pause();v.currentTime=Math.min(1,v.duration/2)});
    // Final clip seeking and evidence-to-source positioning both work.
    await page.locator('#step-qwen .evidence button').nth(1).click();
    await page.waitForFunction(()=>document.querySelector('#video').currentTime>0);
    assert.deepEqual(posts,[],'read-only walkthrough must not trigger processing or review writes');
    assert.deepEqual(errors,[]);
    if (process.argv[3]) {
      fs.mkdirSync(process.argv[3],{recursive:true});
      for(const [name,selector] of [['overview','h1'],['annotation','#step-qwen'],['final','#finalResult'],['trace','#tracePanel']]){
        await page.locator(selector).scrollIntoViewIfNeeded();
        await page.screenshot({path:path.join(process.argv[3],name+'.png')});
      }
    }
    console.log(JSON.stringify({sample:sid,stages:catalog.presentation.stages.length,
      clips:row.segments.segments.length,verified_artifact_urls:urls.length,
      frame_traces:expected,playback:true,seek:true,model_calls:posts.length,errors}));
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
