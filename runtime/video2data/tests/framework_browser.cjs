// Read-only browser acceptance against a real review publication.
const {chromium}=require('playwright');
const fs=require('fs');
(async()=>{
  const [url,output,sample]=process.argv.slice(2);
  const browser=await chromium.launch({headless:true,channel:'chrome'});
  const page=await browser.newPage({viewport:{width:1440,height:1050}});
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto(url,{waitUntil:'networkidle'});
  await page.waitForFunction(()=>typeof data!=='undefined'&&data.rows?.length);
  await page.selectOption('#sample',sample);
  await page.waitForFunction(s=>row.sample_id===s,sample);
  await page.locator('#video').evaluate(v=>v.readyState>=1?null:new Promise(r=>v.addEventListener('loadedmetadata',r,{once:true})));
  const count=await page.evaluate(()=>row.quality.frame_count);
  const traces=[];
  for(const n of [...new Set([0,Math.floor(count/2),count-1])]){
    await page.locator('#timeline').evaluate((e,v)=>{e.value=v;e.dispatchEvent(new Event('input',{bubbles:true}));},n);
    await page.waitForFunction(n=>document.querySelector('#frameLabel').textContent.includes('源帧 '+n),n);
    await page.click('#trace');
    await page.waitForFunction(n=>{try{return JSON.parse(document.querySelector('#traceResult').textContent).source_frame_index===n}catch{return false}},n);
    const trace=await page.locator('#traceResult').textContent();
    const value=JSON.parse(trace);
    if(!value.source_sha256||!value.code_sha256||!value.parameters||!value.segment)throw Error('trace_incomplete');
    traces.push({frame:n,pts:value.source_pts_seconds,has_pose:!!value.pose});
  }
  const before=await page.locator('#video').evaluate(v=>{v.muted=true;return v.currentTime});
  await page.locator('#video').evaluate(v=>{v.currentTime=0;return v.play()});
  await page.waitForFunction(()=>document.querySelector('#video').currentTime>.4);
  await page.locator('#video').evaluate(v=>v.pause());
  const meta=await page.evaluate(()=>({run_id:data.verification.run_id,version:data.manifest.dataset_version,
    samples:data.rows.length,human_reviewed:data.manifest.human_reviewed,training_eligible:data.rows.some(r=>r.training_eligible),
    order:data.processing_order}));
  if(meta.training_eligible||meta.human_reviewed!==0)throw Error('invalid_review_admission');
  await page.screenshot({path:output+'.png',fullPage:true});
  const result={passed:errors.length===0,...meta,trace_checks:traces,video_played:true,review_writes:0,js_errors:errors};
  fs.writeFileSync(output+'.json',JSON.stringify(result,null,2));
  console.log(JSON.stringify(result));await browser.close();if(errors.length)process.exitCode=1;
})().catch(e=>{console.error(e);process.exit(1)});
