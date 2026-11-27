/* The first-pass Terra/Luna comparison uses only identical, completed videos. */
(() => {
  'use strict';
  const params = new URLSearchParams(location.search);
  if (params.get('compare') !== 'terra-luna') return;
  const make = (tag, text, cls) => {
    const e = document.createElement(tag);
    if (text !== undefined) e.textContent = text;
    if (cls) e.className = cls;
    return e;
  };
  const terra = 'window_terra', luna = 'window_luna';
  const section = make('section');
  section.id = 'terra-luna';
  const title = make('h2', 'Terra、Luna 与人工标注逐条对照');
  const status = make('p', '正在读取两版结果…', 'muted small');
  section.append(title, status);
  document.querySelector('main').prepend(section);
  const complete = (r, id) => r.versions[id]?.execution === 'succeeded';
  const state = (r, id) => r.versions[id]?.state;
  const flag = (r, id) => state(r, id) === 'reject';
  const label = (r, id) => !complete(r, id) ? '未完整' : ({
    reject: '报问题', review: '未定', retain_candidate: '未见明确问题',
  }[state(r, id)] || '无结论');
  const reason = (r, id) => r.versions[id]?.reason_preview?.filter(Boolean).slice(0, 2).join('；');
  const humanReasons = r => [...r.human.issue_labels, r.human.custom_reason, r.human.notes].filter(Boolean).join('；');
  const metrics = (rows, id) => {
    const positive = rows.filter(r => r.human.status === 'problem');
    const negative = rows.filter(r => r.human.status === 'ok');
    return {
      hit: positive.filter(r => flag(r,id)).length, positive: positive.length,
      positiveReview: positive.filter(r => state(r,id)==='review').length,
      negativeReview: negative.filter(r => state(r,id)==='review').length,
      negativeClear: negative.filter(r => state(r,id)==='retain_candidate').length,
      dispute: negative.filter(r => flag(r,id)).length, negative: negative.length,
    };
  };
  function table(headers, target) {
    const wrap = make('div', undefined, 'table-wrap'), table = make('table');
    const head = make('thead'), tr = make('tr'), body = make('tbody');
    for (const h of headers) tr.append(make('th', h));
    head.append(tr); table.append(head, body); wrap.append(table); target.append(wrap);
    return body;
  }
  function line(tbody, cells) {
    const tr = make('tr');
    for (const c of cells) {
      const td = make('td');
      if (c instanceof Node) td.append(c); else td.textContent = c;
      tr.append(td);
    }
    tbody.append(tr);
  }
  function build(data) {
    const paired = data.rows.filter(r => complete(r,terra) && complete(r,luna));
    const missing = data.rows.filter(r => !complete(r,terra) || !complete(r,luna));
    const T = metrics(paired,terra), L = metrics(paired,luna);
    const whole = id => data.rows.filter(r => complete(r,id)).length;
    status.textContent = '分窗口版：Terra ' + whole(terra) + '/' + data.rows.length +
      '、Luna ' + whole(luna) + '/' + data.rows.length + ' 条完整。下表使用两者都完成的 ' + paired.length +
      ' 条（人标问题 ' + T.positive + ' 条、正常 ' + T.negative + ' 条）。整段版各 ' +
      whole('whole_terra') + ' 条开发样本；最新逐帧复查也不混入这张表。';
    const note = make('p');
    const hitLeader = T.hit === L.hit ? '两版报到的人标问题一样多' :
      (T.hit > L.hit ? 'Terra' : 'Luna')+' 报到的人标问题更多';
    const disputeLeader = T.dispute === L.dispute ? '两版在人标正常视频上的分歧数相同' :
      (T.dispute < L.dispute ? 'Terra' : 'Luna')+' 较少把人标正常的视频报成问题';
    note.append(make('strong', hitLeader+'，'+disputeLeader+'。'));
    note.append(document.createTextNode(' “找回”按视频计：人标有问题且模型也报问题，两边指出的原因可能不同。'));
    section.append(note);
    const totals = table(['版本', '人标问题中报问题', '人标正常中报问题', '人标问题中未定', '人标正常中未定', '人标正常且未见问题'], section);
    for (const [name,m] of [['Terra',T],['Luna',L]]) {
      line(totals,[name,m.hit+'/'+m.positive,m.dispute+'/'+m.negative,m.positiveReview,m.negativeReview,m.negativeClear]);
    }
    const positive = paired.filter(r => r.human.status==='problem');
    const both = positive.filter(r => flag(r,terra)&&flag(r,luna)).length;
    const onlyT = positive.filter(r => flag(r,terra)&&!flag(r,luna)).length;
    const onlyL = positive.filter(r => !flag(r,terra)&&flag(r,luna)).length;
    section.append(make('p','两者都报 '+both+' 条、仅 Terra '+onlyT+' 条、仅 Luna '+onlyL+' 条、两者都没明确报 '+(positive.length-both-onlyT-onlyL)+' 条。'));
    const categories = make('details');
    categories.append(make('summary','按人工标注原因看：报到这条和报中同一类分开算'));
    const reasons = table(['原人标原因', '同批人标条数', 'Terra 报到 / 同类', 'Luna 报到 / 同类'],categories);
    for (const item of data.human_reasons) {
      const rows = positive.filter(r => r.human.issue_types.includes(item.id));
      if (!rows.length) continue;
      const cell = id => rows.filter(r=>flag(r,id)).length+' / '+rows.filter(r=>flag(r,id)&&r.versions[id].issue_codes.includes(item.id)).length;
      line(reasons,[item.label,rows.length,cell(terra),cell(luna)]);
    }
    categories.append(make('p','同一条可有多个人标原因；同名类别也需要点开核对是否指同一段画面。','muted small'));
    section.append(categories);
    const other = make('details');
    other.append(make('summary','与 DeepSeek、Qwen 放到同一批上比较'));
    const refs = [terra,luna,'window_deepseek1017','window_qwen38'];
    const same = paired.filter(r=>refs.every(id=>complete(r,id)));
    const modelNames = ['Terra','Luna','DeepSeek1017','Qwen3.8'];
    other.append(make('p','四版共同完整返回 '+same.length+' 条。','muted small'));
    const four = table(['版本', '人标问题中报问题', '人标正常中报问题'],other);
    for (const [i,id] of refs.entries()) {
      const m=metrics(same,id);
      line(four,[modelNames[i],m.hit+'/'+m.positive,m.dispute+'/'+m.negative]);
    }
    section.append(other,make('h3','逐条看视频'));
    const filters = make('div',undefined,'filters'), choice = make('select'), search = make('input');
    const groups = [
      ['positive','人标有问题',positive],
      ['only_terra','仅 Terra 报到人标问题',positive.filter(r=>flag(r,terra)&&!flag(r,luna))],
      ['only_luna','仅 Luna 报到人标问题',positive.filter(r=>!flag(r,terra)&&flag(r,luna))],
      ['neither','两者均未明确报到人标问题',positive.filter(r=>!flag(r,terra)&&!flag(r,luna))],
      ['normal_disagreement','人标正常，至少一个模型报问题',paired.filter(r=>r.human.status==='ok'&&(flag(r,terra)||flag(r,luna)))],
      ['all','全部共同完成',paired],['incomplete','未纳入：未完整',missing],
    ];
    for(const [id,text,rows] of groups)choice.add(new Option(text+'（'+rows.length+'）',id));
    if (groups.some(g=>g[0]===params.get('group'))) choice.value=params.get('group');
    search.type='search';search.placeholder='搜索视频编号、任务或人标原因';search.setAttribute('aria-label',search.placeholder);
    choice.setAttribute('aria-label','分歧类型');filters.append(choice,search);section.append(filters);
    const body=table(['视频', '原人工标注', 'Terra 分窗口', 'Luna 分窗口', '操作'],section);
    const pager=make('div',undefined,'pager'), count=make('span',undefined,'muted small');
    const prev=make('button','上一页','action'),next=make('button','下一页','action');
    const buttons=make('div');buttons.append(prev,next);pager.append(count,buttons);section.append(pager);
    let page=0;
    function draw(){
      const term=search.value.trim().toLowerCase();
      const rows=groups.find(g=>g[0]===choice.value)[2].filter(r=>
        (r.sample_id+' '+r.human.task_name+' '+humanReasons(r)).toLowerCase().includes(term));
      const pages=Math.max(1,Math.ceil(rows.length/12));page=Math.min(page,pages-1);
      body.replaceChildren();
      for(const r of rows.slice(page*12,(page+1)*12)){
        const title=make('div');title.append(make('strong',r.human.task_name),make('p',r.sample_id,'small muted'));
        const link=make('a','看视频和证据');
        link.href='original.html?'+new URLSearchParams({scope:'all',compare:'terra-luna',group:choice.value,sample:r.sample_id})+'#terra-luna';
        const verdict=id=>{const box=make('div');box.append(make('strong',label(r,id)));if(complete(r,id)&&reason(r,id))box.append(make('p',reason(r,id),'small muted'));return box};
        line(body,[title,(r.human.status==='ok'?'正常':'有问题')+(humanReasons(r)?' · '+humanReasons(r):''),verdict(terra),verdict(luna),link]);
      }
      count.textContent=rows.length+' 条 · 第 '+(page+1)+' / '+pages+' 页';
      prev.disabled=page===0;next.disabled=page+1>=pages;
    }
    choice.onchange=search.oninput=()=>{page=0;draw()};
    prev.onclick=()=>{page--;draw()};next.onclick=()=>{page++;draw()};draw();
    window.terraLunaComparisonReady=true;
    if(location.hash==='#terra-luna')section.scrollIntoView();
  }
  fetch('live_human_compare.json',{cache:'no-store'}).then(r=>{
    if(!r.ok)throw Error('对照数据暂不可用');return r.json();
  }).then(build).catch(e=>{status.textContent=e.message});
})();
