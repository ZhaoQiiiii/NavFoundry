// Read-only QA of real data. The review-write test uses the isolated pytest HTTP fixture.
const {chromium}=require('playwright');
const fs=require('fs');
const path=require('path');
(async()=>{
  const output=process.argv[2];fs.mkdirSync(output,{recursive:true});
  const browser=await chromium.launch({headless:true,channel:'chrome'});
  const page=await browser.newPage({viewport:{width:1440,height:1050}});
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto(process.argv[3]||'http://127.0.0.1:8113/',{waitUntil:'networkidle'});
  await page.waitForFunction(()=>document.getElementById('sample').options.length===10);
  await page.waitForFunction(()=>document.getElementById('video').readyState>=2);
  const initial=await page.locator('#sample').inputValue();
  await page.locator('#video').evaluate(v=>{v.muted=true;return v.play()});
  await page.waitForFunction(()=>document.getElementById('video').currentTime>.3);
  await page.locator('#video').evaluate(v=>v.pause());
  await page.locator('#timeline').evaluate(el=>{el.value='80';el.dispatchEvent(new Event('input'))});
  await page.waitForFunction(()=>document.getElementById('frameLabel').textContent.includes('源帧 80'));
  await page.locator('#trace').click();
  await page.waitForFunction(()=>document.getElementById('traceResult').textContent.includes('"source_frame_index": 80'));
  const trace=JSON.parse(await page.locator('#traceResult').textContent());
  await page.screenshot({path:path.join(output,'bypassing-review.png'),fullPage:true});
  await page.selectOption('#sample','spatialvid_a5303d8f');
  await page.waitForFunction(()=>document.getElementById('video').readyState>=2);
  await page.locator('#timeline').evaluate(el=>{el.value='200';el.dispatchEvent(new Event('input'))});
  await page.waitForFunction(()=>document.getElementById('frameLabel').textContent.includes('源帧 200'));
  const poseInfo=await page.locator('#poseInfo').textContent();
  const exactIndex=await page.evaluate(()=>data.rows.find(r=>r.sample_id==='spatialvid_a5303d8f').source_pose.rows[40].source_frame_index);
  await page.locator('#timeline').evaluate((el,index)=>{el.value=String(index);el.dispatchEvent(new Event('input'))},exactIndex);
  await page.waitForFunction(()=>document.getElementById('poseInfo').textContent.includes('当前帧有位姿'));
  const canvas=await page.locator('#plot').boundingBox();
  await page.mouse.move(canvas.x+100,canvas.y+100);await page.mouse.down();
  await page.mouse.move(canvas.x+180,canvas.y+130);await page.mouse.up();
  await page.mouse.wheel(0,100);
  await page.screenshot({path:path.join(output,'spatialvid-review.png'),fullPage:true});
  const noOverflow=await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth);
  const report={initial_sample:initial,video_playback:true,seek_source_frame:80,trace_frame:trace.source_frame_index,
    trace_hash:trace.source_sha256,spatialvid_pose:poseInfo,exact_source_pose_frame:exactIndex,rotation_and_zoom_events:true,
    review_writes_on_real_samples:0,semantic_evidence_buttons:await page.locator('#semantic button').count(),
    model_status:await page.locator('#modelState').textContent(),js_errors:errors,no_horizontal_overflow:noOverflow};
  fs.writeFileSync(path.join(output,'browser-check.json'),JSON.stringify(report,null,2));
  console.log(JSON.stringify(report,null,2));await browser.close();
  if(errors.length||!noOverflow)process.exitCode=1;
})().catch(e=>{console.error(e);process.exit(1)});
