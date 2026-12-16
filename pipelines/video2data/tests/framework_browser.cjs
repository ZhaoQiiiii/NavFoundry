// Current Run browser acceptance: four-stage manual viewer + /lineage record view.
// Usage: node framework_browser.cjs <run-server-url> <output-prefix> [sample-id]
const {chromium}=require('playwright');
const fs=require('fs');
(async()=>{
  const [url,output,sample]=process.argv.slice(2);
  const origin=new URL(url).origin;
  const browser=await chromium.launch({headless:true,channel:'chrome'});
  const page=await browser.newPage({viewport:{width:1440,height:1050}});
  const errors=[],writes=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('request',r=>{if(r.method()!=='GET')writes.push(r.url())});
  await page.goto(new URL('/manual',origin).href,{waitUntil:'domcontentloaded'});
  await page.locator('#stage-vipe').waitFor();
  const state=await page.evaluate(()=>fetch('/api/stages').then(r=>r.json()));
  if(state.stages.length!==4)throw Error('expected_four_stages');
  if(sample){
    await page.locator('#sample').selectOption(sample);
    await page.waitForFunction(s=>document.querySelector('#sample').value===s,sample);
  }
  await page.goto(new URL('/lineage',origin).href,{waitUntil:'domcontentloaded'});
  await page.waitForFunction(()=>window.lineageReady===true||document.querySelector('#graph')?.textContent?.length>0);
  const lineage=await page.evaluate(()=>fetch('/api/lineage-view').then(r=>r.json()));
  if(lineage.run_id!==state.run_id)throw Error('run_id_mismatch');
  if(!Array.isArray(lineage.stages)||lineage.stages.length<4)throw Error('lineage_stages_missing');
  const meta={run_id:state.run_id,stages:state.stages.map(s=>s.stage),
    lineage_stages:lineage.stages.map(s=>s.stage),namespace:lineage.namespace||null,
    execution:lineage.execution||null,writes,js_errors:errors};
  const passed=errors.length===0&&writes.length===0;
  if(output){
    await page.screenshot({path:output+'.png',fullPage:true});
    fs.writeFileSync(output+'.json',JSON.stringify({passed,...meta},null,2));
  }
  console.log(JSON.stringify({passed,...meta}));
  await browser.close();
  if(!passed)process.exitCode=1;
})().catch(e=>{console.error(e);process.exit(1)});
