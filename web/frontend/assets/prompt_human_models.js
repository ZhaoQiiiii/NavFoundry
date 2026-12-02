/* Show saved model runs beside the video, keyed by the selected sample. */
(() => {
  'use strict';
  const make = (tag, value, className) => {
    const node = document.createElement(tag);
    if (value) node.textContent = value;
    if (className) node.className = className;
    return node;
  };
  const cache = new Map();
  function read(path) {
    const url = new URL(path, location.href);
    if (url.origin !== location.origin) throw new Error('无效的结果地址');
    if (!cache.has(url.href)) {
      cache.set(url.href, fetch(url).then(response => {
        if (!response.ok) throw new Error('结果读取失败');
        return response.json();
      }).catch(error => {
        cache.delete(url.href);
        throw error;
      }));
    }
    return cache.get(url.href);
  }
  const labels = {
    ok: '未报问题', problem: '报问题', uncertain: '不确定', excluded: '剔除',
    incomplete: '未完成', unreviewed: '未参与', failed: '执行失败',
    reject: '报问题', review: '未定', retain_candidate: '未见明确问题', unfinished: '未完成',
    checked_clear: '保留', model_reported_problem: '剔除 · 模型报问题',
    evidence_insufficient: '剔除 · 证据不足',
    consistent: '符合指令', inconsistent: '不符合指令',
    abnormal: '报问题', no_visible_anomaly: '未见明显异常', clear_anomaly: '明确异常',
    pending: '未完成', not_started: '未开始', caption_ready: 'Caption 已生成',
  };
  const label = state => labels[state] || state;
  const text = (panel, value) => { if (value) panel.append(make('p', value)); };
  function entry(parent, title, state, summary, load, show, open) {
    const item = make('details', '', 'auto-result');
    item.append(make('summary', title + ' · ' + label(state)));
    parent.append(item);
    text(item, summary);
    if (open) item.open = true;
    if (!load) return;
    item.addEventListener('toggle', async () => {
      if (!item.open || item.dataset.loaded) return;
      item.dataset.loaded = '1';
      const body = make('div', '正在读取详细结果…');
      item.append(body);
      try {
        const data = await load();
        body.replaceChildren();
        show(body, data);
      } catch (_) {
        delete item.dataset.loaded;
        body.remove();
        const message = make('p', '详细结果读取失败，重新展开可重试。', 'muted small');
        item.append(message);
        item.addEventListener('toggle', () => message.remove(), {once: true});
      }
    });
  }
  function evidence(panel, video, times) {
    const buttons = make('div', '', 'auto-evidence');
    for (const time of new Set(times.filter(Number.isFinite))) {
      const button = make('button', time.toFixed(2) + ' 秒');
      button.type = 'button';
      button.onclick = () => {
        video.currentTime = time;
        video.scrollIntoView({block: 'nearest'});
      };
      buttons.append(button);
    }
    if (buttons.childElementCount) panel.append(buttons);
  }
  function raw(panel, value) {
    const details = make('details');
    details.append(make('summary', '展开原始记录'), make('pre', JSON.stringify(value, null, 2)));
    panel.append(details);
  }
  function group(panel, title, count) {
    const section = make('details', '', 'auto-group');
    section.open = true;
    section.append(make('summary', title + '（' + count + '）'));
    panel.append(section);
    return section;
  }
  function modelSources() {
    return Promise.allSettled([
      read('live_human_compare.json'), read('dense_review.json'), read('prompt_human_archives.json'),
    ]);
  }

  window.loadPromptHumanVersions = async () => {
    const [live, dense, archive] = await modelSources();
    const denseVersions = dense.value?.rows.map(({version, title}) => [version, title]) || [];
    return [
      ['指令跟随与画面检查', 'live', live.value?.versions.map(({id, title}) => [id, title]) || []],
      ['逐帧复查', 'dense', [...new Map(denseVersions)]],
      ['历次自动标注与画面筛查', 'archive', archive.value?.map(({id, title}) => [id, title]) || []],
    ];
  };

  window.renderPromptHumanModels = async (panel, row, video, version = 'all') => {
    const loading = make('p', '正在读取标注结果…', 'muted');
    panel.replaceChildren(make('h2', '自动标注'), loading);
    const sid = row.sample_id;
    const [live, dense, archive] = await modelSources();
    if (loading.parentNode !== panel) return;
    loading.remove();
    const single = version !== 'all';
    const include = (source, id) => !single || version === source + ':' + id;
    if (live.status === 'fulfilled' && (!single || version.startsWith('live:'))) {
      const versions = live.value.rows.find(sample => sample.sample_id === sid)?.versions || {};
      const selected = live.value.versions.filter(({id}) => include('live', id));
      const section = single ? panel : group(panel, '指令跟随与画面检查', selected.length);
      for (const {id, title} of selected) {
        const result = versions[id];
        entry(section, title, result?.state || 'unreviewed', result?.reason_preview?.join(' / '),
          result && (result.successful_calls || result.failed_calls) ? () => read(result.detail_url) : null,
          (body, detail) => {
            for (const call of detail.calls || []) {
              if (!call.judgment) { text(body, '此项调用未完成。'); continue; }
              text(body, call.judgment.summary);
              for (const finding of call.judgment.findings || []) {
                text(body, finding.reason);
                evidence(body, video, (detail.frames || []).filter(frame =>
                  finding.evidence_frames?.includes(frame.source_frame)).map(frame => frame.pts_s));
              }
            }
            raw(body, detail.calls || []);
          }, single);
      }
    } else if (live.status === 'rejected' && (!single || version.startsWith('live:'))) {
      text(panel, '指令跟随与画面检查结果读取失败。');
    }

    if (dense.status === 'fulfilled' && (!single || version.startsWith('dense:'))) {
      const records = dense.value.rows.filter(sample => sample.sample_id === sid && include('dense', sample.version));
      const section = single ? panel : group(panel, '逐帧复查', records.length);
      if (!records.length) text(section, '这条视频没有该版本的逐帧复查记录。');
      for (const result of records) {
        const status = result.execution === 'failed' ? 'failed' : result.basis || '尚未返回';
        entry(section, result.title, status, '', result.detail_url ? () => read(result.detail_url) : null,
          (body, detail) => {
            text(body, detail.summary || detail.error);
            for (const check of detail.checks || []) {
              text(body, check.reason);
              evidence(body, video, (detail.evidence || []).filter(frame =>
                check.evidence_frames?.includes(frame.frame)).map(frame => frame.pts));
            }
            raw(body, detail);
          }, single);
      }
    } else if (dense.status === 'rejected' && (!single || version.startsWith('dense:'))) {
      text(panel, '逐帧复查结果读取失败。');
    }

    if (archive.status === 'fulfilled' && (!single || version.startsWith('archive:'))) {
      const selected = archive.value.filter(({id}) => include('archive', id));
      const section = single ? panel : group(panel, '历次自动标注与画面筛查', selected.length);
      for (const {id, title, samples} of selected) {
        const sample = samples[sid];
        entry(section, title, sample?.status || 'unreviewed', sample?.reasons.join(' / '),
          sample?.status !== 'unreviewed' && sample
            ? async () => (await read(id + '.json')).videos.find(video => video.sample_id === sid) : null,
          (body, detail) => {
            text(body, detail.notes);
            text(body, detail.custom_reason);
            const comparison = detail.caption_comparison;
            if (comparison) {
              for (const [title, caption, screening] of [
                ['旧版 Caption', comparison.old, comparison.old_screening],
                ['新版 Caption', comparison.new, comparison.new_screening],
              ]) {
                body.append(make('h3', title));
                text(body, caption || '暂无文本');
                if (screening) text(body, '对应画面筛查：' + label(screening));
              }
            }
            for (const finding of detail.findings || []) {
              text(body, [finding.label, label(finding.status), finding.observation].filter(Boolean).join(' · '));
              evidence(body, video, finding.evidence_times || []);
            }
            if (detail.record || detail.findings?.length) raw(body, detail.record || detail.findings);
          }, single);
      }
    } else if (archive.status === 'rejected' && (!single || version.startsWith('archive:'))) {
      text(panel, '历次自动标注读取失败。');
    }
  };
})();
