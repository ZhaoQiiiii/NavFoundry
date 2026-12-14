// Managed dataset review acceptance: phase1 training clips or sequence frames.
// Usage: node managed_review_browser.cjs <url> <out> [phase1|sequence]
const {chromium} = require('playwright');
const fs = require('fs');
const path = require('path');

(async () => {
  const [url, out, kindArgument] = process.argv.slice(2);
  const kind = kindArgument || 'phase1';
  if (!['phase1', 'sequence'].includes(kind)) throw Error('unknown_review_kind');
  fs.mkdirSync(out, {recursive: true});
  const browser = await chromium.launch({headless: true, channel: 'chrome'});
  const page = await browser.newPage({viewport: {width: 1440, height: 1000}});
  const errors = [];
  const failed = [];
  const sampleRequests = [];
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('requestfailed', (request) => failed.push(request.url()));
  page.on('request', (request) => {
    if (request.url().includes('/api/sample')) sampleRequests.push(request.url());
  });
  await page.goto(url, {waitUntil: 'networkidle'});
  await page.waitForFunction(() => {
    const meta = document.querySelector('#dataset-meta');
    return meta && !meta.textContent.includes('正在读取');
  });

  const clips = await page.locator('#clip-select option').evaluateAll(
    (options) => options.filter((option) => option.value).length);
  if (clips < 2) throw Error('expected_two_videos_with_multiple_clips');
  const videos = await page.locator('#video-select option').evaluateAll(
    (options) => options.filter((option) => option.value).length);
  if (videos < 2) throw Error('expected_two_video_choices');
  await page.locator('#clip-select').selectOption({index: 1});
  await page.locator('#clip-select').selectOption({index: 2});
  await page.locator('#clip-select').selectOption({index: 1});

  await page.locator('#load-depth').click();
  await page.waitForFunction(() => document.querySelector('#depth-image').src.startsWith('blob:'));
  const depthWidth = await page.evaluate(() => document.querySelector('#depth-image').naturalWidth);
  if (kind === 'sequence') {
    if (depthWidth !== 5) throw Error('depth_preview_width');
    const note = await page.locator('#sequence-note').textContent();
    if (!note.includes('训练窗口由 ZeroWAM 生成')) throw Error('sequence_note_missing');
    if (await page.locator('#sample-field').isVisible()) throw Error('sample_field_visible');
    if (await page.locator('#state-goal-panel').isVisible()) throw Error('state_goal_visible');
    if (sampleRequests.length) throw Error('sample_request_sent');
  } else if (depthWidth !== 160) {
    throw Error('depth_preview_width');
  }

  await page.locator('#load-color').click();
  await page.waitForFunction(() => document.querySelector('#status').textContent.includes('color_not_available'));

  await page.locator('#load-trajectory').click();
  await page.waitForFunction(() => document.querySelector('#trajectory-json').textContent.includes('"frames"'));
  await page.locator('#stage-select').selectOption('sampling');
  await page.waitForFunction(() => document.querySelector('#report-json').textContent.includes('"stage": "sampling"'));

  await page.locator('#reviewer').fill('browser-tester');
  await page.locator('#comment').fill('browser acceptance decision');
  await page.locator('[data-decision="keep"]').click();
  await page.waitForFunction(() => document.querySelector('#decision-status').textContent.includes('已记录'));
  const saved = await page.request.get(new URL('/api/decisions', url).href);
  const decisions = (await saved.json()).decisions;
  if (!decisions.some((row) => row.comment === 'browser acceptance decision')) {
    throw Error('decision_not_persisted');
  }
  await page.reload({waitUntil: 'networkidle'});
  await page.waitForFunction(() => {
    const meta = document.querySelector('#dataset-meta');
    return meta && !meta.textContent.includes('正在读取');
  });
  const reread = await page.request.get(new URL('/api/decisions', url).href);
  const afterReload = (await reread.json()).decisions;
  if (afterReload.length !== decisions.length) throw Error('decision_not_read_after_reload');

  await page.screenshot({path: path.join(out, 'dataset-review.png'), fullPage: true});
  await page.setViewportSize({width: 390, height: 844});
  if (!await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1)) {
    throw Error('mobile_overflow');
  }
  const result = {passed: errors.length === 0 && failed.length === 0,
                  kind, clips, decisions: afterReload.length,
                  sample_requests: sampleRequests.length,
                  js_errors: errors, failed_requests: failed};
  fs.writeFileSync(path.join(out, 'verification.json'), JSON.stringify(result, null, 2));
  console.log(JSON.stringify(result));
  await browser.close();
  if (!result.passed) process.exitCode = 1;
})().catch((error) => { console.error(error); process.exit(1); });
