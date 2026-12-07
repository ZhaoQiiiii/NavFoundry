/* Read-only model results inside the original report and annotation layouts. */
(() => {
  'use strict';
  const root = new URL('.', document.currentScript.src);
  const humanOnly = document.currentScript.hasAttribute('data-human-only');
  const focusPair = new URLSearchParams(location.search).get('compare') === 'terra-luna';
  const $ = id => document.getElementById(id);
  const make = (tag, value) => {
    const node = document.createElement(tag);
    if (value !== undefined) node.textContent = value;
    return node;
  };
  const firstLabel = {
    reject: '报问题', review: '首轮未定', retain_candidate: '未见明确问题', unfinished: '未完成',
  };
  const denseLabel = {
    checked_clear: '保留', model_reported_problem: '剔除：模型报问题',
    evidence_insufficient: '剔除：证据不足',
  };
  const get = async path => {
    const url = new URL(path, root);
    if (url.origin !== root.origin) throw Error('无效的结果链接');
    const response = await fetch(url, {cache: 'no-store'});
    if (!response.ok) throw Error('结果还未发布');
    return response.json();
  };
  let models = new Map(), reviewed = new Map(), titles = new Map(), prompts = {}, translations = {}, loaded = false;
  const report = new Map([...document.querySelectorAll('article .review[data-id]')].map(input => {
    const article = input.closest('article');
    const panel = make('details');
    panel.className = 'original-live-review';
    panel.append(make('summary', '人工标注与各版模型结果'));
    article.querySelector('video').after(panel);
    return [input.dataset.id, {panel, player: article.querySelector('video'), article}];
  }));
  const dialog = $('video-dialog');
  const modal = dialog && make('section');
  if (modal) {
    modal.className = 'original-live-review';
    if (humanOnly) $('video-details').before(modal);
    else $('video-details').after(modal);
  }
  const style = make('style', '.original-live-review{margin:12px 0;padding:10px 12px;border:1px solid #d6dce5;border-radius:8px;color:inherit}.original-live-review summary{cursor:pointer;font-weight:600}.original-live-review details{margin:8px 0;padding:7px 8px;border:1px solid #d6dce5;border-radius:6px}.original-live-review button{margin:3px 5px 3px 0;cursor:pointer}.original-live-review pre{max-height:230px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere}.original-live-row{display:block;margin-top:5px;font-size:.85em}.original-live-review h4{margin:.8em 0 .4em}');
  document.head.append(style);
  const versionsOf = sid => Object.entries(models.get(sid)?.versions || {});
  const denseOf = sid => reviewed.get(sid) || [];
  const showDense = row => denseLabel[row.basis] || (row.execution === 'failed' ? '执行失败' : '尚未返回');
  const readyCount = sid => denseOf(sid).filter(r => r.execution === 'succeeded').length;
  const humanLabel = h => ({ok:'正常',problem:'有问题',uncertain:'不确定',unreviewed:'未标注'}[h.status] || '未标注');
  const humanReasons = h => [...(h.issue_labels || []), h.custom_reason, h.notes].filter(Boolean);
  const instructionIssue = h => h.issue_types?.includes('instruction_not_followed');

  function promptBox(sid) {
    const source = prompts[sid];
    if (!source) return null;
    const box = make('details');
    box.className = 'original-live-prompt';
    box.append(make('summary', '生成 Prompt · 中文与英文对照'));
    // Keep the original source verbatim. Expand only the clips being read.
    box.addEventListener('toggle', () => {
      if (!box.open || box.dataset.loaded) return;
      box.dataset.loaded = '1';
      const line = make('p');
      line.append(make('strong', '短指令（原人标页显示）：'), document.createTextNode(source.instruction));
      const translation = translations[sid];
      if (translation) {
        box.append(line, make('strong', '生成时的长 Prompt（辅助译文）'));
        for (const segment of translation.segments) {
          box.append(make('p', segment.zh));
        }
        const english = make('details');
        english.append(make('summary', '对照完整英文原文'), make('pre', source.prompt));
        box.append(english);
        const reader = make('a', '逐条看视频、中文 Prompt 和人标');
        reader.href = new URL('prompt_human.html?sample=' + encodeURIComponent(sid), root);
        box.append(reader);
        return;
      }
      const full = make('pre', source.prompt);
      full.style.cssText = 'white-space:pre-wrap;overflow-wrap:anywhere;max-height:24em;overflow:auto';
      box.append(line, make('strong', '实际生成 Prompt（原文）'), full);
    });
    return box;
  }

  function bindDetails(parent, label, path, build) {
    const details = make('details');
    details.append(make('summary', label));
    parent.append(details);
    if (!path) return;
    details.addEventListener('toggle', async () => {
      if (!details.open || details.dataset.loaded) return;
      details.dataset.loaded = '1';
      try { build(details, await get(path)); }
      catch (err) {
        delete details.dataset.loaded;
        const prior = details.querySelector('.original-live-error');
        if (prior) prior.remove();
        const note = make('p', err.message);
        note.className = 'original-live-error';
        details.append(note);
      }
    });
  }

  function timeButton(container, player, pts) {
    if (!Number.isFinite(pts)) return;
    const button = make('button', pts.toFixed(2) + ' 秒');
    button.type = 'button';
    button.addEventListener('click', () => {
      const seek = () => { player.currentTime = pts; };
      if (player.readyState) seek();
      else { player.addEventListener('loadedmetadata', seek, {once: true}); player.load(); }
      player.scrollIntoView({block: 'nearest'});
    });
    container.append(button);
  }

  function rawBlock(parent, raw) {
    if (!raw) return;
    const details = make('details');
    details.append(make('summary', '模型原回答'), make('pre', JSON.stringify(raw, null, 2)));
    parent.append(details);
  }

  function draw(parent, sid, player) {
    if (!loaded) { parent.replaceChildren(make('p', '正在读取模型结果…')); return; }
    const signature = JSON.stringify([sid, versionsOf(sid), denseOf(sid)]);
    if (parent.dataset.signature === signature) return;
    parent.dataset.signature = signature;
    parent.replaceChildren();
    const row = models.get(sid);
    if (!row) { parent.append(make('p', '未找到这个编号的对照结果。')); return; }
    const h = row.human;
    const label = humanLabel(h), reasons = humanReasons(h);
    parent.append(make('p', '原人工标注：' + label + (reasons.length ? ' · ' + reasons.join('；') : '')));
    const prompt = promptBox(sid);
    if (prompt) { parent.append(prompt); prompt.open = true; }
    if (humanOnly) return;
    const dense = denseOf(sid);
    const denseSection = focusPair ? make('details') : parent;
    if (dense.length) {
      denseSection.append(make(focusPair ? 'summary' : 'h4', '逐帧复查（另一轮）'));
      for (const r of dense) {
        bindDetails(denseSection, r.title + ' · ' + showDense(r) + '｜人标：' + label,
          r.execution === 'succeeded' ? r.detail_url : null, (details, d) => {
            details.append(make('p', d.summary));
            for (const c of (d.checks || []).filter(c => c.result === 'problem' || c.result === 'insufficient')) {
              details.append(make('p', (c.subject ? c.subject + '：' : '') + c.reason));
              for (const f of (d.evidence || []).filter(f => c.evidence_frames.includes(f.frame))) {
                timeButton(details, player, f.pts);
              }
            }
            rawBlock(details, d.window_answers || d.raw_answer);
          });
      }
    }
    parent.append(make('h4', focusPair ? 'Terra、Luna · 首轮分窗口结果' : '首轮各版结果'));
    const rest = focusPair ? make('details') : parent;
    if (focusPair) rest.append(make('summary','其他首轮版本'));
    const pairIds = ['window_terra','window_luna'];
    const ordered = focusPair ? versionsOf(sid).sort(([a],[b])=>(pairIds.indexOf(a)+3)%3-(pairIds.indexOf(b)+3)%3) : versionsOf(sid);
    for (const [id, v] of ordered) {
      const container = focusPair && !pairIds.includes(id) ? rest : parent;
      bindDetails(container, (titles.get(id) || id) + ' · ' + (v.execution==='succeeded' ? firstLabel[v.state] || '无结论' : '未完整') + '｜人标：' + label,
        v.successful_calls || v.failed_calls ? v.detail_url : null, (details, d) => {
          for (const c of d.calls || []) {
            if (c.execution !== 'succeeded') { details.append(make('p', '调用未完成')); continue; }
            details.append(make('p', c.judgment.summary));
            for (const f of c.judgment.findings || []) {
              details.append(make('p', f.reason));
              for (const frame of (d.frames || []).filter(x => f.evidence_frames.includes(x.source_frame))) {
                timeButton(details, player, frame.pts_s);
              }
            }
          }
          rawBlock(details, (d.calls || []).map(c => c.judgment).filter(Boolean));
        });
    }
    if (focusPair) {
      parent.append(rest);
      if (dense.length) parent.append(denseSection);
    }
    parent.append(make('p', '模型和人标不一致时，请对照视频和证据。证据不足不等于确认异常。'));
  }

  function renderOriginalRows() {
    for (const tr of $('rows')?.rows || []) {
      const sid = tr.querySelector('code')?.textContent;
      if (!sid || !models.has(sid)) continue;
      const h = models.get(sid).human;
      if (!tr.querySelector('.prompt-reader-link')) {
        const reader = make('a', '看中文 Prompt');
        reader.href = new URL('prompt_human.html?sample=' + encodeURIComponent(sid), root);
        reader.className = 'prompt-reader-link original-live-row';
        tr.lastElementChild.append(reader);
      }
      const reasonCell = tr.cells[3];
      if (humanOnly && reasonCell && !reasonCell.querySelector('.original-human-summary')) {
        const labels = humanReasons(h);
        const line = make('small', '原人标：' + humanLabel(h) + (labels.length ? ' · ' + labels.join('；') : ''));
        line.className = 'original-human-summary original-live-row';
        reasonCell.append(line);
      }
      if (reasonCell && instructionIssue(h) && !reasonCell.querySelector('.original-live-prompt')) {
        const box = promptBox(sid);
        if (box) reasonCell.append(box);
      }
      if (humanOnly) continue;
      let note = tr.querySelector('.original-live-row:not(.prompt-reader-link)');
      if (!note) {
        note = make('small');
        note.className = 'original-live-row';
        tr.lastElementChild.append(note);
      }
      const n = readyCount(sid);
      note.textContent = n ? '逐帧复查已返回 ' + n + ' 版' : '可查看各版首轮结果';
    }
  }
  if ($('rows')) new MutationObserver(renderOriginalRows).observe($('rows'), {childList: true});
  function drawModal() {
    if (modal && dialog.open) draw(modal, new URLSearchParams(location.search).get('sample'), $('player'));
  }
  window.addEventListener('feedback-sample-change', () => queueMicrotask(drawModal));
  for (const [sid, {panel, player}] of report) {
    const box = make('div');
    panel.append(box);
    panel.addEventListener('toggle', () => { if (panel.open) draw(box, sid, player); });
  }
  async function refresh() {
    try {
      const [human, dense, promptSource, translated] = await Promise.all([
        get('live_human_compare.json'),
        humanOnly ? {rows:[]} : get('dense_review.json'),
        loaded ? prompts : get('original_review_prompts.json'),
        loaded ? translations : get('prompt_human_translations.json').catch(() => ({})),
      ]);
      prompts = promptSource;
      translations = translated;
      titles = new Map(human.versions.map(v => [v.id, v.title]));
      models = new Map(human.rows.map(r => [r.sample_id, r]));
      reviewed = new Map();
      for (const row of dense.rows) {
        if (!reviewed.has(row.sample_id)) reviewed.set(row.sample_id, []);
        reviewed.get(row.sample_id).push(row);
      }
      loaded = true;
      renderOriginalRows();
      drawModal();
      for (const [sid, {panel, player}] of report) {
        const n = readyCount(sid);
        panel.firstElementChild.textContent = '人工标注与各版模型结果' + (n ? ' · 逐帧已回 ' + n + ' 版' : '');
        if (panel.open) draw(panel.lastElementChild, sid, player);
      }
      window.originalLiveReviewReady = true;
    } catch (_) { /* The original review UI is still available. */ }
  }
  const params = new URLSearchParams(location.search);
  const sample = params.get('sample');
  if (params.get('scope') === 'all' && $('status-filter')) {
    $('status-filter').value = 'all';
    $('status-filter').dispatchEvent(new Event('change'));
  }
  const reason = params.get('reason');
  if (!humanOnly && reason && $('reason-filter') &&
      [...$('reason-filter').options].some(option => option.value === reason)) {
    $('reason-filter').value = reason;
    $('reason-filter').dispatchEvent(new Event('change'));
  }
  if (report.has(sample)) {
    const {article, panel} = report.get(sample);
    panel.open = true;
    article.scrollIntoView({block: 'start'});
  }
  refresh();
  setInterval(refresh, 20000);
})();
