// Read-only interaction checks plus exportable diagrams for handoff documents.
const {chromium}=require('playwright');
const fs=require('fs');const path=require('path');
(async()=>{
  const [url,out]=process.argv.slice(2);fs.mkdirSync(out,{recursive:true});
  const browser=await chromium.launch({headless:true,channel:'chrome'});
  const page=await browser.newPage({viewport:{width:1600,height:1100},deviceScaleFactor:2});
  const errors=[],writes=[];page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(r.method()!=='GET')writes.push(r.url())});
  await page.goto(url,{waitUntil:'networkidle'});await page.waitForFunction(()=>window.architectureReady===true);
  const response=await page.request.get(new URL('/api/architecture',url).href);const spec=await response.json();
  if(!spec.verification.passed)throw Error('architecture_check_failed');
  if(await page.locator('#taskRow .task').count()!==7)throw Error('seven_responsibilities_required');
  for(const id of spec.modules.map(m=>m.id)){
    const target=page.locator('[data-module="'+id+'"]').first();await target.click();
    if(!await page.locator('#moduleDetails').textContent())throw Error('missing_module_io');
    if(await page.evaluate(()=>window.activeModule)!==id)throw Error('module_selection_failed');
  }
  await page.locator('[data-module="segmentation"]').click();
  await page.getByText('scene_only、事件/任务/动作切分待实现',{exact:false}).waitFor();
  await page.locator('#architectureFigure').screenshot({path:path.join(out,'code-architecture.png')});
  await page.locator('#system').screenshot({path:path.join(out,'architecture-with-details.png')});
  await page.locator('#operators').screenshot({path:path.join(out,'operator-recipes.png')});
  await page.locator('#extension').screenshot({path:path.join(out,'extension-contracts.png')});
  await page.locator('#expandTree').click();
  if(await page.locator('#expandTree').getAttribute('aria-expanded')!=='true')throw Error('tree_expand_failed');
  await page.locator('#code').screenshot({path:path.join(out,'code-tree.png')});
  await page.locator('#expandTree').click();
  if(!await page.locator('#codeTree').textContent().then(t=>t.includes('event_clip/  【规划】')))throw Error('planned_status_missing');
  if(await page.locator('#liveState').textContent().then(t=>t.includes('undefined')))throw Error('missing_run_identity');
  await page.screenshot({path:path.join(out,'architecture-page.png'),fullPage:true});
  await page.setViewportSize({width:390,height:844});
  if(!await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+1))throw Error('mobile_overflow');
  await page.screenshot({path:path.join(out,'architecture-mobile.png'),fullPage:true});
  const result={passed:!errors.length&&!writes.length,modules:spec.modules.length,categories:7,
    source_check:spec.verification,js_errors:errors,writes:writes.length};
  fs.writeFileSync(path.join(out,'verification.json'),JSON.stringify(result,null,2));
  console.log(JSON.stringify(result));await browser.close();if(!result.passed)process.exitCode=1;
})().catch(e=>{console.error(e);process.exit(1)});
