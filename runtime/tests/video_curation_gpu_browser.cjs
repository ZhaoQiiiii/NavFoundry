// Read-only checks against the actual GPU release; no real review is submitted.
const {chromium}=require('playwright');
const fs=require('fs');
const path=require('path');
(async()=>{
  const output=process.argv[2],url=process.argv[3];
  const browser=await chromium.launch({headless:true,channel:'chrome'});
  const page=await browser.newPage({viewport:{width:1440,height:1050}});
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto(url,{waitUntil:'networkidle'});
  await page.waitForFunction(()=>document.querySelector('#semantic button'));
  const target=Number((await page.locator('#semantic button').nth(3).innerText()).replace('帧 ',''));
  await page.locator('#semantic button').nth(3).click();
  await page.waitForFunction(n=>document.querySelector('#frameLabel').textContent.includes('源帧 '+n),target);
  await page.locator('#trace').click();
  await page.waitForFunction(n=>document.querySelector('#traceResult').textContent.includes('"source_frame_index": '+n),target);
  const trace=JSON.parse(await page.locator('#traceResult').textContent());
  const pose=await page.locator('#poseInfo').innerText();
  if(!pose.includes('当前帧有位姿'))throw new Error('evidence_frame_pose_not_linked');
  await page.selectOption('#sample','vertical_moving_1de9d80081b6');
  await page.waitForFunction(()=>document.querySelector('#steps').textContent.includes('1 个失败'));
  const failedSteps=await page.locator('#steps').innerText();
  const failedPose=await page.locator('#poseInfo').innerText();
  if(failedPose.includes('当前帧有位姿'))throw new Error('failed_pose_displayed_as_valid');
  await page.screenshot({path:path.join(output,'failed-trajectory-review.png'),fullPage:true});
  const data=await page.evaluate(()=>({version:data.manifest.dataset_version,rows:data.rows.length,
    human_reviews:data.manifest.human_reviewed,training_eligible:data.rows.some(r=>r.training_eligible)}));
  if(data.human_reviews!==0||data.training_eligible)throw new Error('review_or_training_state_invalid');
  const report={passed:!errors.length,...data,evidence_button_source_frame:target,trace_frame:trace.source_frame_index,
    pose_at_evidence_frame:pose,failed_trajectory_state:failedSteps,failed_pose_view:failedPose,
    review_writes_on_real_samples:0,js_errors:errors};
  fs.writeFileSync(path.join(output,'browser-gpu-check.json'),JSON.stringify(report,null,2));
  console.log(JSON.stringify(report,null,2));await browser.close();
  if(errors.length)process.exitCode=1;
})().catch(e=>{console.error(e);process.exit(1)});
