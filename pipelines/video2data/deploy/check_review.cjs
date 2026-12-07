// CLI browser check of the running read-only UI; no page/API stubs.
const path = require('path');
const { chromium } = require('playwright');
(async () => {
  const browser = await chromium.launch({ headless: true, channel: 'chrome' });
  const page = await browser.newPage({ viewport: { width: 1320, height: 1040 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(process.env.REVIEW_URL || 'http://127.0.0.1:8097/', { waitUntil: 'networkidle' });
  console.log('loaded', await page.evaluate(()=>({status:document.querySelector('#status').textContent, rows:document.querySelectorAll('#details tr').length, ready:document.querySelector('#video').readyState, error:document.querySelector('#video').error?.message})));
  await page.waitForFunction(() => document.querySelector('#details tr'));
  await page.waitForFunction(() => document.querySelector('#video').readyState >= 2);
  const initial = await page.locator('#status').innerText();
  await page.locator('#slider').evaluate(el => { el.value = 12; el.dispatchEvent(new Event('input')); });
  console.log('slider',await page.evaluate(()=>({time:document.querySelector('#video').currentTime,number:document.querySelector('#number').textContent,ready:document.querySelector('#video').readyState})));
  await page.waitForFunction(() => Math.abs(document.querySelector('#video').currentTime - 1.201) < .02);
  const row = await page.locator('#number').innerText();
  if (!row.startsWith('12 /')) throw Error('frame_slider_not_linked');
  await page.locator('#video').evaluate(el => el.currentTime = 2.201);
  await page.waitForFunction(() => document.querySelector('#slider').value === '22');
  await page.screenshot({ path: process.env.SCREENSHOT || '/tmp/drone-lineage-review.png', fullPage: true });
  if (errors.length) throw Error(errors.join('\n'));
  console.log(JSON.stringify({ status: initial, video_and_slider_linked: true, console_errors: errors }));
  await browser.close();
})().catch(error => { console.error(error.message); process.exit(1); });
