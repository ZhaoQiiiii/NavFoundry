// Read-only UI checks: measured timings, all independent samples, no review edits.
const {chromium}=require('playwright'),fs=require('fs'),path=require('path');
(async()=>{
 const [url,out]=process.argv.slice(2);fs.mkdirSync(out,{recursive:true});
 const browser=await chromium.launch({headless:true,channel:'chrome',args:['--no-proxy-server']});
 const page=await browser.newPage({viewport:{width:1500,height:1100},deviceScaleFactor:2});
 const errors=[],writes=[];page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(r.method()!=='GET')writes.push(r.url())});
 await page.goto(url,{waitUntil:'domcontentloaded'});await page.waitForFunction(()=>window.timingReady);
 const data=await (await page.request.get(new URL('/api/catalog',url).href)).json();
 if(await page.locator('#samples tr').count()!==data.rows.length)throw Error('sample_count_mismatch');
 if(await page.locator('#requests tr').count()!==data.benchmark.model_requests.length)throw Error('request_count_mismatch');
 const count=await page.locator('#details details').count();if(count<20)throw Error('missing_nested_timings');
 await page.selectOption('#sample',data.rows[1].sample_id);
 if((await page.locator('#details').textContent()).includes(data.rows[0].sample_id.slice(-8)))throw Error('sample_filter_failed');
 await page.selectOption('#sample','');
 await page.screenshot({path:path.join(out,'timing-desktop.png'),fullPage:true});
 await page.setViewportSize({width:390,height:844});
 if(!await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1))throw Error('mobile_overflow');
 await page.screenshot({path:path.join(out,'timing-mobile.png'),fullPage:true});
 console.log(JSON.stringify({passed:errors.length===0&&writes.length===0,samples:data.rows.length,requests:data.benchmark.model_requests.length,nested_sections:count,errors,writes}));
 await browser.close();if(errors.length||writes.length)process.exitCode=1;
})().catch(e=>{console.error(e);process.exit(1)});
