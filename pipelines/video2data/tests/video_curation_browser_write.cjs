// Only runs against the explicitly isolated synthetic fixture on port 8116.
const {chromium}=require('playwright');
const fs=require('fs');
(async()=>{
  const browser=await chromium.launch({headless:true,channel:'chrome'});
  const page=await browser.newPage({viewport:{width:1440,height:1000}});
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto('http://127.0.0.1:8116/',{waitUntil:'networkidle'});
  const old=await page.evaluate(()=>data.manifest.dataset_version);
  if(await page.locator('#sample').inputValue()!=='test_video')throw Error('not_isolated_fixture');
  await page.locator('#reviewer').fill('隔离浏览器测试');
  await page.locator('#decision').selectOption('keep');
  await page.locator('#comment').fill('合成测试素材，不计入真实人工复核。');
  await page.locator('#captionEdit').fill('隔离测试修订描述');
  await page.locator('#save').click();
  await page.waitForFunction(()=>document.getElementById('saveStatus').textContent.includes('已保存'));
  page.on('dialog',d=>d.accept());
  await page.locator('#publish').click();
  await page.waitForURL(/version=review_/);
  await page.waitForFunction(()=>typeof data!=='undefined'&&data.rows?.[0]?.human_caption==='隔离测试修订描述');
  const version=await page.evaluate(()=>data.manifest.dataset_version);
  if(old===version)throw Error('new_version_not_created');
  await page.getByLabel('冻结版本',{exact:true}).selectOption(old);
  await page.waitForFunction(()=>typeof data!=='undefined'&&data.rows?.[0]?.human_review_status==='pending');
  const report={synthetic_test_only:true,review_saved:true,new_publication:version,old_publication:old,old_version_unchanged:true,js_errors:errors};
  fs.writeFileSync(process.argv[2],JSON.stringify(report,null,2));
  console.log(JSON.stringify(report));await browser.close();
  if(errors.length)process.exitCode=1;
})().catch(e=>{console.error(e);process.exit(1)});
