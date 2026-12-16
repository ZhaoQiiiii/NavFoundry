// Read-only acceptance for the human-facing single-stage viewer.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
(async()=>{
  const browser=await chromium.launch({headless:true,
    ...(process.env.CHROME_PATH?{executablePath:process.env.CHROME_PATH}:{})});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:1000}});
    const errors=[],writes=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(r.method()!=='GET')writes.push(r.url())});
    await page.goto(process.argv[2]);
    await page.locator('#stage-vipe').waitFor();
    const state=await page.evaluate(()=>fetch('/api/stages').then(r=>r.json()));
    assert.deepEqual(state.stages.map(s=>s.stage),['register','quality','analysis','vipe']);
    assert.equal(await page.locator('.stage').count(),4);
    assert.equal(await page.locator('#stage-caption').count(),0);
    assert.equal(await page.locator('#stage-segments').count(),0);
    assert.equal(await page.locator('#stage-publish').count(),0);
    await page.locator('#stage-quality').click();
    await page.getByRole('heading',{name:'逐帧清晰度 · 实测曲线'}).waitFor();
    await page.locator('.plot path').waitFor();
    assert.match(await page.locator('#viewer').innerText(),/实际解码帧/);
    assert.equal(await page.locator('#viewer pre:visible').count(),0);
    await page.waitForFunction(()=>document.querySelector('#sourceVideo')?.readyState>=1);
    await page.locator('#stage-analysis').click();
    await page.waitForFunction(()=>document.querySelector('#viewer h2')?.textContent.includes('镜头检测'));
    const missing=state.stages.find(s=>s.execution==='not_executed');
    if(missing){
      await page.locator('#stage-'+missing.stage).click();
      await page.getByText('本阶段还没有执行。这里不放示例图，也不显示“完成”。',{exact:true}).waitFor();
    }
    if(process.argv[3]){
      fs.mkdirSync(process.argv[3],{recursive:true});
      await page.screenshot({path:path.join(process.argv[3],'manual-results.png')});
    }
    assert.deepEqual(errors,[]);assert.deepEqual(writes,[]);
    console.log(JSON.stringify({stages:4,visual_results:true,model_requests:0,writes,errors}));
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
