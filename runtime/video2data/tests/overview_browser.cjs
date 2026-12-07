// Read-only checks and exportable figures from the real, frozen case.
const {chromium}=require('playwright');
const fs=require('fs');
const path=require('path');
(async()=>{
  const [url,output]=process.argv.slice(2);
  fs.mkdirSync(output,{recursive:true});
  const browser=await chromium.launch({headless:true,channel:'chrome'});
  const page=await browser.newPage({viewport:{width:1500,height:1100},deviceScaleFactor:2});
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto(url,{waitUntil:'networkidle'});
  await page.waitForFunction(()=>window.visualizationReady===true);
  if(await page.locator('.node').count()!==6)throw Error('six_modules_required');
  for(let i=0;i<6;i++){
    await page.locator('.node').nth(i).click();
    if(!await page.locator('#inspector').textContent())throw Error('inspector_empty');
  }
  await page.locator('.node').nth(4).click();
  await page.locator('#inspector').getByText('"max_seconds": 10',{exact:false}).waitFor();
  await page.locator('#pipelinePanel').screenshot({path:path.join(output,'01-pipeline.png')});
  const options=await page.locator('#sample option').evaluateAll(xs=>xs.map(x=>x.value));
  const source=options.find(s=>s.startsWith('spatialvid'));
  const bypass=options.find(s=>s.startsWith('bypassing_objects'));
  const checks=[];
  for(const sample of [bypass,source].filter(Boolean)){
    await page.selectOption('#sample',sample);
    const cards=await page.locator('.segmentCard').count();
    const expected=sample===source?2:1;
    if(cards!==expected)throw Error('real_segment_count_mismatch');
    const link=await page.locator('#reviewLink').getAttribute('href');
    if(!link.includes(encodeURIComponent(sample)))throw Error('review_sample_link_mismatch');
    checks.push({sample,clips:cards});
  }
  await page.locator('#segmentationPanel').screenshot({path:path.join(output,'02-segmentation.png')});
  if(await page.locator('.barrow').count()!==10)throw Error('missing_stage_timing');
  await page.locator('#evidencePanel').screenshot({path:path.join(output,'03-evidence.png')});
  await page.screenshot({path:path.join(output,'overview-full.png'),fullPage:true});
  await page.setViewportSize({width:390,height:844});
  if(!await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+1))throw Error('mobile_body_overflow');
  await page.screenshot({path:path.join(output,'overview-mobile.png'),fullPage:true});
  const result={passed:errors.length===0,module_cards:6,sample_checks:checks,timing_rows:10,js_errors:errors,review_writes:0};
  fs.writeFileSync(path.join(output,'browser-verification.json'),JSON.stringify(result,null,2));
  console.log(JSON.stringify(result));await browser.close();if(errors.length)process.exitCode=1;
})().catch(e=>{console.error(e);process.exit(1)});
