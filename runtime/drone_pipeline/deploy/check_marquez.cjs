// Real Marquez 0.50 Web UI check. No mocked requests or replacement graph.
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');
(async () => {
  const output = process.env.EVIDENCE_DIR || '/tmp/drone-lineage-web';
  fs.mkdirSync(output, { recursive: true });
  const browser = await chromium.launch({ headless: true, channel: 'chrome' });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    const errors = [], graphs = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('response', async response => {
      if (response.url().includes('/api/v1/lineage?') && response.ok()) {
        const data = await response.json();
        if (Array.isArray(data.graph)) graphs.push(data);
      }
    });
    const base = process.env.MARQUEZ_URL || 'http://127.0.0.1:13000';
    // External font requests can stay pending; wait for actual graph content,
    // not global network idleness, which is unrelated to API/UI readiness.
    await page.goto(base + '/lineage/job/wfzf_mine_review_v1/mine_rosbag_to_review?depth=1', { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => {
      const text = document.body.innerText;
      return text.includes('mine_rosbag_to_review') && text.includes('source_') && text.includes('review_');
    }, undefined, { timeout: 30000 });
    await page.screenshot({ path: path.join(output, 'marquez_graph.png'), fullPage: true });
    if (!graphs.length || graphs.at(-1).graph.length !== 3) throw Error('expected_real_three_node_graph_missing');
    const job = graphs.at(-1).graph.find(node => node.type === 'JOB');
    if (!job || job.data.latestRun.state !== 'COMPLETED') throw Error('latest_job_not_completed');
    // The untruncated text belongs to the header, not the clickable SVG node.
    // The mini-map has a duplicate text node; the final one is the main graph.
    await page.getByText('mine_rosbag_to_r...', { exact: true }).last().click();
    await page.waitForFunction(() => new URLSearchParams(location.search).has('tableLevelNode'));
    await page.waitForFunction(() => [...document.querySelectorAll('.MuiDrawer-paper')].some(el => el.textContent.includes('mine_rosbag_to_review') && el.textContent.includes('COMPLETED')));
    await page.waitForFunction(() => [...document.querySelectorAll('.MuiDrawer-paper')].some(el => el.textContent.includes('mine_rosbag_to_review') && Math.abs(el.getBoundingClientRect().right - innerWidth) < 2));
    await page.screenshot({ path: path.join(output, 'marquez_job.png'), fullPage: true });
    await page.getByRole('tab', { name: /run history/i }).click();
    const runResponse = await page.request.get(base + '/api/v1/namespaces/wfzf_mine_review_v1/jobs/mine_rosbag_to_review/runs?limit=100&offset=0');
    if (!runResponse.ok()) throw Error('run_history_request_failed');
    const history = (await runResponse.json()).runs;
    if (!history || history.length < 2) throw Error('historical_runs_missing');
    await page.screenshot({ path: path.join(output, 'marquez_history.png'), fullPage: true });
    if (errors.length) throw Error(errors.join('\n'));
    const result = { passed: true, real_graph_nodes: graphs.at(-1).graph.length,
      latest_run_id: job.data.latestRun.id, job_drawer_opened: true, history_run_count: history.length, page_errors: errors };
    fs.writeFileSync(path.join(output, 'marquez_web_check.json'), JSON.stringify(result, null, 2));
    console.log(JSON.stringify(result));
  } finally { await browser.close(); }
})().catch(error => { console.error(error.message); process.exit(1); });
