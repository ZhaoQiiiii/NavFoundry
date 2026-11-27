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
    await page.locator('#stage-publish').waitFor();
    const state=await page.evaluate(()=>fetch('/api/stages').then(r=>r.json()));
    assert.equal(await page.locator('.stage').count(),10);
    await page.locator('#stage-quality').click();
    await page.getByRole('heading',{name:'逐帧清晰度 · 实测曲线'}).waitFor();
    await page.locator('.plot path').waitFor();
    assert.match(await page.locator('#viewer').innerText(),/实际解码帧/);
    assert.equal(await page.locator('#viewer pre:visible').count(),0);
    await page.waitForFunction(()=>document.querySelector('#sourceVideo')?.readyState>=1);
    if(state.published){
      await page.locator('#stage-qwen').click();
      await page.getByText('① 不看参考，独立观察',{exact:true}).first().waitFor();
      assert(await page.locator('.evidence img').count()>0);
      await page.locator('#stage-semantic_gate').click();
      await page.locator('.reviewline').first().waitFor();
      await page.locator('#stage-segments').click();
      await page.locator('.clips video').first().waitFor();
      const count=await page.locator('.clips video').count();
      assert(count>0);
      await page.waitForFunction(()=>[...document.querySelectorAll('.clips video')].every(v=>v.readyState>=1));
      await page.getByRole('button',{name:'查这段首帧',exact:true}).first().click();
      await page.getByRole('heading',{name:'片段 → 原视频 → 本次处理',exact:true}).waitFor();
      assert.match(await page.locator('.trace').innerText(),/原视频帧号/);
      await page.locator('#stage-publish').click();
      await page.getByRole('link',{name:'打开本批血缘图'}).waitFor();
    }else{
      const missing=state.stages.find(s=>s.execution==='not_executed');
      if(missing){
        await page.locator('#stage-'+missing.stage).click();
        await page.getByText('本阶段还没有执行。这里不放示例图，也不显示“完成”。',{exact:true}).waitFor();
      }
    }
    if(process.argv[3]){
      fs.mkdirSync(process.argv[3],{recursive:true});
      await page.screenshot({path:path.join(process.argv[3],'manual-results.png')});
    }
    assert.deepEqual(errors,[]);assert.deepEqual(writes,[]);
    console.log(JSON.stringify({stages:10,published:state.published,visual_results:true,model_requests:0,writes,errors}));
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
