// Source-scoped sequence review acceptance.
// Usage: node managed_review_browser.cjs <root-url> <out> [expected-depth-width]
const {chromium} = require('playwright');
const fs = require('fs');
const path = require('path');

(async () => {
  const [rootUrl, out, widthArgument] = process.argv.slice(2);
  const expectedDepthWidth = widthArgument ? Number(widthArgument) : null;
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

  const waitOverview = async () => {
    await page.waitForFunction(() => {
      const meta = document.querySelector('#overview-meta');
      return meta && !meta.textContent.includes('正在读取');
    });
  };
  const waitSource = async () => {
    await page.waitForFunction(() => {
      const meta = document.querySelector('#dataset-meta');
      return meta && !meta.textContent.includes('正在读取');
    });
  };
  const overview = async () => page.evaluate(() => {
    return JSON.parse(document.querySelector('#overview-data').textContent);
  });

  await page.goto(rootUrl, {waitUntil: 'networkidle'});
  await waitOverview();
  const data = await overview();
  if (!data.sources || data.sources.length < 2) {
    throw Error('expected_two_sources');
  }
  const sourceA = data.sources.find((source) => source.status === 'succeeded');
  const sourceB = data.sources.find((source) => source.status === 'failed');
  if (!sourceA || !sourceB) throw Error('expected_success_and_failed_source');

  const rows = async () => page.locator('#source-list li').count();
  const totalRows = await rows();
  if (totalRows !== data.sources.length) throw Error('overview_row_count');
  await page.locator('#source-search').fill(sourceB.name);
  await page.waitForFunction(() => document.querySelectorAll('#source-list li').length === 1);
  await page.locator('#source-search').fill('');
  await page.locator('#status-filter').selectOption('failed');
  await page.waitForFunction(() => document.querySelectorAll('#source-list li').length === 1);
  const failedLink = await page.locator('#source-list a').first().getAttribute('href');
  if (!failedLink.includes('video_' + sourceB.video_id)) throw Error('failed_source_link');
  await page.locator('#status-filter').selectOption('');
  await page.waitForFunction(() => document.querySelectorAll('#source-list li').length > 1);

  // Open the successful source.
  await page.goto(new URL(sourceA.review_path, rootUrl + '/').href,
                  {waitUntil: 'networkidle'});
  await waitSource();
  if (await page.locator('#sample-field').count()) throw Error('sample_field_present');
  if (await page.locator('#state-goal-panel').count()) throw Error('state_goal_present');
  const note = await page.locator('#sequence-note').textContent();
  if (!note.includes('ZeroWAM')) throw Error('sequence_note_missing');
  const clips = await page.locator('#clip-select option').evaluateAll(
    (options) => options.filter((option) => option.value).length);
  if (clips < 1) throw Error('expected_source_clip');

  await page.locator('#load-depth').click();
  await page.waitForFunction(() => document.querySelector('#depth-image').src.startsWith('blob:'));
  const depthWidth = await page.evaluate(() => document.querySelector('#depth-image').naturalWidth);
  if (expectedDepthWidth !== null && depthWidth !== expectedDepthWidth) {
    throw Error(`depth_preview_width: expected ${expectedDepthWidth}, got ${depthWidth}`);
  }
  if (depthWidth <= 0) throw Error('depth_preview_width_missing');

  await page.locator('#load-trajectory').click();
  await page.waitForFunction(() => document.querySelector('#trajectory-json').textContent.includes('"frames"'));
  await page.locator('#stage-select').selectOption('sampling');
  await page.waitForFunction(() => document.querySelector('#report-json').textContent.includes('"stage": "sampling"'));

  await page.locator('#reviewer').fill('browser-tester');
  await page.locator('#comment').fill('browser acceptance decision');
  await page.locator('[data-decision="keep"]').click();
  await page.waitForFunction(() => document.querySelector('#decision-status').textContent.includes('已记录'));
  const apiA = new URL('/api/videos/video_' + sourceA.video_id + '/decisions', rootUrl).href;
  const savedA = await (await page.request.get(apiA)).json();
  if (!savedA.decisions.some((row) => row.comment === 'browser acceptance decision')) {
    throw Error('decision_not_persisted');
  }

  // Open the failed source and confirm isolation.
  await page.goto(new URL(sourceB.review_path, rootUrl + '/').href,
                  {waitUntil: 'networkidle'});
  await waitSource();
  const statusB = await page.locator('#status-filter').count();
  const reportB = await page.request.get(
    new URL('/api/videos/video_' + sourceB.video_id + '/reports?stage=vipe',
            rootUrl).href);
  if (reportB.status() !== 200) throw Error('failed_source_report');
  const apiB = new URL('/api/videos/video_' + sourceB.video_id + '/decisions', rootUrl).href;
  const savedB = await (await page.request.get(apiB)).json();
  if (savedB.decisions.some((row) => row.comment === 'browser acceptance decision')) {
    throw Error('decision_leaked_between_sources');
  }
  if (statusB) throw Error('status_filter_on_source_page');

  await page.screenshot({path: path.join(out, 'dataset-review.png'), fullPage: true});
  await page.setViewportSize({width: 390, height: 844});
  if (!await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1)) {
    throw Error('mobile_overflow');
  }
  if (sampleRequests.length) throw Error('sample_request_sent');
  const result = {passed: errors.length === 0 && failed.length === 0,
                  sources: data.sources.length, clips, depth_width: depthWidth,
                  decisions: savedA.decisions.length,
                  sample_requests: sampleRequests.length,
                  js_errors: errors, failed_requests: failed};
  fs.writeFileSync(path.join(out, 'verification.json'), JSON.stringify(result, null, 2));
  console.log(JSON.stringify(result));
  await browser.close();
  if (!result.passed) process.exitCode = 1;
})().catch((error) => { console.error(error); process.exit(1); });
