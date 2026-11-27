// Read-only acceptance on real data; never submit a human review.
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
(async () => {
  const [url, output] = process.argv.slice(2);
  const browser = await chromium.launch({ headless: true, channel: 'chrome' });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1060 } });
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.goto(url, { waitUntil: 'networkidle' });
  await page.waitForFunction(() => document.querySelectorAll('#generationSteps .step').length === 4);
  const catalog = await (await page.request.get(url + 'api/catalog')).json();
  if (catalog.rows.length !== 6) throw new Error('not_six_videos');
  const sample = catalog.rows.find(r => r.sample_id.startsWith('bypassing_objects'));
  await page.selectOption('#sample', sample.sample_id);
  await page.waitForFunction(() => document.querySelector('#video').readyState >= 2);
  await page.locator('#video').evaluate(v => v.play());
  await page.waitForFunction(() => document.querySelector('#video').currentTime > .5);
  await page.locator('#video').evaluate(v => v.pause());
  const points = [];
  for (const n of [0, Math.floor(sample.quality.frame_count / 2), sample.quality.frame_count - 1]) {
    await page.locator('#timeline').evaluate((e, n) => { e.value = n; e.dispatchEvent(new Event('input')); }, n);
    await page.waitForFunction(n => document.querySelector('#frameLabel').textContent.includes('源帧 ' + n + ' /'), n);
    await page.locator('#trace').click();
    await page.waitForFunction(n => {
      try { return JSON.parse(document.querySelector('#traceResult').textContent).source_frame_index === n; }
      catch { return false; }
    }, n);
    const record = JSON.parse(await page.locator('#traceResult').textContent());
    if (record.source_frame_index !== n || Math.abs(record.source_pts_seconds - sample.quality.pts[n]) > 1e-6) throw new Error('trace_frame_or_pts_mismatch');
    if (record.source_record.generation_id !== sample.source.generation_id || record.source_sha256 !== sample.source.sha256) throw new Error('generation_trace_not_connected');
    if (!record.source_record.generation.video_record.job_id) throw new Error('missing_real_service_job');
    points.push({ frame: record.source_frame_index, pts: record.source_pts_seconds, generation_id: record.source_record.generation_id, pose: !!record.pose });
  }
  if (catalog.reviews.some(r => r.reviewer_type === 'human') || catalog.rows.some(r => r.training_eligible)) throw new Error('review_boundary_changed');
  await page.screenshot({ path: path.join(output, 'navgen-review.png'), fullPage: true });
  const result = { passed: !errors.length, videos: 6, source_frames: points, real_review_writes: 0, errors };
  fs.writeFileSync(path.join(output, 'browser-verification.json'), JSON.stringify(result, null, 2));
  console.log(JSON.stringify(result));
  await browser.close();
  if (errors.length) process.exitCode = 1;
})().catch(e => { console.error(e); process.exit(1); });
