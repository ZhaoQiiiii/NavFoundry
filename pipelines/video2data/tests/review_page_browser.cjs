// Static single-file review page acceptance opened through file://.
// Usage: node review_page_browser.cjs <file-url> <output-dir>
const {chromium} = require('playwright');
const fs = require('fs');
const path = require('path');

(async () => {
  const [pageUrl, out] = process.argv.slice(2);
  fs.mkdirSync(out, {recursive: true});
  const browser = await chromium.launch({headless: true, channel: 'chrome'});
  const page = await browser.newPage({viewport: {width: 1440, height: 1000}});
  const errors = [];
  const failed = [];
  const requests = [];
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('requestfailed', (request) => failed.push(request.url()));
  page.on('request', (request) => {
    if (request.url() !== pageUrl) requests.push(request.url());
  });
  try {
    await page.goto(pageUrl, {waitUntil: 'load'});
    await page.waitForFunction(() => {
      const meta = document.querySelector('#dataset-meta');
      return meta && !meta.textContent.includes('正在读取');
    });
    const metaText = await page.locator('#dataset-meta').textContent();
    if (!metaText.includes('training_eligible=false')) {
      throw Error(`training_eligible_missing: ${metaText}`);
    }
    await page.locator('#lineage-panel').waitFor();
    const lineageText = await page.locator('#lineage-panel').innerText();
    if (!lineageText.includes('执行血缘') || !lineageText.includes('register')) {
      throw Error(`lineage_panel_missing: ${lineageText}`);
    }
    const sourceCount = await page.locator('#source-list li').count();
    if (sourceCount !== 2) throw Error(`source_count: ${sourceCount}`);
    const failedButton = page.locator('#source-list li button').filter({hasText: 'failed'}).first();
    const failedText = await failedButton.textContent();
    if (!failedText.includes('vipe_process_failed') || !failedText.includes('别名：')) {
      throw Error(`source_reasons_or_aliases_missing: ${failedText}`);
    }
    await page.locator('#source-search').fill('alert');
    await page.waitForFunction(() => document.querySelectorAll('#source-list li').length === 1);
    await page.locator('#source-search').fill('');
    await page.locator('#status-filter').selectOption('failed');
    await page.waitForFunction(() => document.querySelectorAll('#source-list li').length === 1);
    await page.locator('#status-filter').selectOption('');
    const goodButton = page.locator('#source-list li button').filter({hasText: 'succeeded'}).first();
    await goodButton.click();
    await page.waitForFunction(() => document.querySelectorAll('#sequence-list .sequence-row').length === 1);
    await page.locator('#sequence-list .sequence-button').first().click();
    await page.waitForFunction(() => !document.querySelector('#sequence-detail').hidden);
    const sequenceMeta = await page.locator('#sequence-meta').textContent();
    for (const field of ['record_color=true', 'start_reason=window_start', 'end_reason=window_end']) {
      if (!sequenceMeta.includes(field)) throw Error(`sequence_field_missing: ${field} / ${sequenceMeta}`);
    }
    const previewCount = await page.locator('#preview-frames img').count();
    if (previewCount !== 6) throw Error(`preview_count: ${previewCount}`);
    await page.waitForFunction(() => {
      const images = [...document.querySelectorAll('#preview-frames img')];
      return images.length === 6 && images.every((image) => image.complete && image.naturalWidth > 0);
    });
    if (await page.locator('#trajectory-svg svg').count() !== 1) {
      throw Error('trajectory_svg_missing');
    }
    await page.locator('#reviewer').fill('reviewer-a');
    await page.locator('#comment').fill('looks good');
    await page.locator('[data-decision="keep"]').click();
    const status = await page.locator('#decision-status').textContent();
    if (!status.includes('keep')) throw Error(`decision_status: ${status}`);
    const stored = await page.evaluate(() => {
      try {
        const key = Object.keys(localStorage).find((name) => name.startsWith('zero-foundry/review:'));
        return key ? JSON.parse(localStorage.getItem(key)) : null;
      } catch (error) {
        return {error: error.message};
      }
    });
    if (!stored || Object.keys(stored).length !== 1) {
      throw Error(`local_storage_decision_missing: ${JSON.stringify(stored)}`);
    }
    const decision = Object.values(stored)[0];
    if (decision.decision !== 'keep' || decision.reviewer !== 'reviewer-a'
        || decision.comment !== 'looks good') {
      throw Error(`decision_payload: ${JSON.stringify(decision)}`);
    }
    const payload = await page.evaluate(async () => {
      const blob = await new Promise((resolve) => {
        const original = URL.createObjectURL;
        URL.createObjectURL = (value) => {
          resolve(value);
          return 'blob:test';
        };
        document.getElementById('export-decisions').click();
        URL.createObjectURL = original;
      });
      return await blob.text();
    });
    const exported = JSON.parse(payload);
    if (exported.schema_version !== 'zero-foundry/sequence-review-decisions'
        || exported.decisions.length !== 1) {
      throw Error(`export_payload: ${payload}`);
    }
    if (errors.length || failed.length || requests.length) {
      throw Error(`external_requests_or_errors: ${JSON.stringify({errors, failed, requests})}`);
    }
    const failContext = await browser.newContext();
    const failPage = await failContext.newPage();
    await failPage.addInitScript(() => {
      Storage.prototype.setItem = function () {
        throw new DOMException('storage disabled', 'QuotaExceededError');
      };
    });
    await failPage.goto(pageUrl, {waitUntil: 'load'});
    await failPage.waitForFunction(() => {
      const meta = document.querySelector('#dataset-meta');
      return meta && !meta.textContent.includes('正在读取');
    });
    await failPage.locator('[data-decision="keep"]').click();
    const failMessage = await failPage.locator('#decision-message').textContent();
    if (failMessage.includes('已保存到浏览器本地')
        || (!failMessage.includes('内存') && !failMessage.includes('未写入'))) {
      throw Error(`storage_failure_message: ${failMessage}`);
    }
    const failStatus = await failPage.locator('#decision-status').textContent();
    if (!failStatus.includes('keep')) throw Error(`storage_failure_memory_decision: ${failStatus}`);
    await failPage.locator('#decision-clear').click();
    const clearMessage = await failPage.locator('#decision-message').textContent();
    if (clearMessage.includes('已清除当前序列的本地意见')) {
      throw Error(`storage_failure_clear_message: ${clearMessage}`);
    }
    await failContext.close();
    fs.writeFileSync(path.join(out, 'result.json'), JSON.stringify({
      passed: true, preview_count: previewCount, requests,
    }, null, 2));
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error.stack || String(error));
  process.exit(1);
});
