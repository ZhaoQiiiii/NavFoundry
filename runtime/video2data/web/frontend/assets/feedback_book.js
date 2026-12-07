/* 只负责翻页。每一页仍从自己的冻结结果绘图，不拼接不同轮次的计数。 */
(()=>{'use strict';
const book=JSON.parse(document.getElementById('feedback-book-data').textContent);
const data=JSON.parse(document.getElementById('feedback-data').textContent);
const make=(tag,text,cls)=>{const el=document.createElement(tag);if(text!==undefined)el.textContent=text;if(cls)el.className=cls;return el;};
const current=book.pages.find(p=>p.id===book.current), index=book.pages.findIndex(p=>p.id===book.current);
const top=document.getElementById('experiment-book'), footer=document.getElementById('book-footer');
const oldNav=document.getElementById('versions');if(oldNav)oldNav.hidden=true;
function link(page,label,cls){const a=make('a',label,cls);a.dataset.bookHref=page.href;a.href=page.href;return a;}
function pager(){const nav=make('div',undefined,'book-pager');
 if(index>0)nav.append(link(book.pages[index-1],'← 上一页实验','book-turn'));
 nav.append(make('span',current?`第 ${current.page} / ${book.pages.length} 页`:(book.current==='human_focus'?'人标 · 排除三类后的对照':'人标 · 排除两项后的统计'),'book-position'));
 if(index>=0&&index<book.pages.length-1)nav.append(link(book.pages[index+1],'下一页实验 →','book-turn'));
 return nav;
}
const line=make('div',undefined,'book-heading');line.append(make('strong','视频筛查 · 各轮结果'),pager());top.append(line);
const tabs=make('nav',undefined,'book-tabs');tabs.setAttribute('aria-label','选择实验页');
for(const page of book.pages){const a=link(page,undefined,'book-tab');if(page.id===book.current)a.setAttribute('aria-current','page');
 a.append(make('span',`第 ${page.page} 页`,'book-number'),make('strong',page.title),make('small',page.scope==='18条回归 + 2条诊断'?page.scope:`${page.total} 条 · ${page.scope}`));tabs.append(a);}
top.append(tabs);
const local=make('p',undefined,'book-note');local.append(link({href:'local_evidence.html'},'新实验 · 自动定位与 A/B/C/D 对照（20条开发 / 40条留出）'));top.append(local);
if(book.inventory?.focus_page){const focus=make('p',undefined,'book-note');focus.append(link({href:book.inventory.focus_page},'排除三类 · 8条逐项对照'));top.append(focus);}
const note=make('p',undefined,'book-note');
if(book.current==='original'){
 note.append(document.createTextNode('这一页保留原始人标和全部原因。后面的物理筛查不采用“不跟随指令”“初始图像不对”两项。'),link({href:'human.html'},'查看人标排除两项后的统计'));
}else if(book.current==='assistant_visual'){
 note.append(document.createTextNode('这一页是助手直接看帧后的结果，没有调用模型接口。保留首轮笔记、加密证据和三份清单，未检出不等于没有异常。'));
}else if(book.current==='regression'){
 note.append(document.createTextNode('这页只含 18 条回归和木架、盒子 2 条诊断，不是 360 条全量重跑。模型报出的原因和时间仍需复核，不能把候选直接当成筛对了。'),link({href:'diagnosis.html'},'查看两条诊断的详细对照'));
}else{
 note.append(document.createTextNode('每页统计各自那一轮结果，点视频可看具体问题和原回答。筛出数量不代表准确率。'));
}
top.append(note);footer.append(pager());
if(current?.model_id){const model=make('p',`模型：${current.model_id}。已与本轮原始结果中的模型名核对。`,'book-note');
 if(current.history_source?.file)model.append(document.createTextNode(` 来源快照：${current.history_source.file}。`));top.append(model);}
if(book.inventory?.entries){const details=make('details',undefined,'book-inventory');
 details.append(make('summary',`历史结果核对：已收录 ${book.inventory.included_deepseek_rounds} 轮 DeepSeek，展开看还有哪些没收录`));
 const list=make('div');for(const item of book.inventory.entries){const row=make('p');const target=book.pages.find(p=>p.id===item.id);
 if(target)row.append(link(target,target.title));else row.append(make('strong',item.title));
 row.append(document.createTextNode(' — '+item.status));list.append(row);}details.append(list);top.append(details);}
const absent=make('p',undefined,'book-absent');absent.hidden=true;top.append(absent);
function updateSample(){const selected=new URLSearchParams(location.search).get('sample');
 for(const a of document.querySelectorAll('[data-book-href]')){const u=new URL(a.dataset.bookHref,location.href);if(selected)u.searchParams.set('sample',selected);a.href=u.href;}
 const missing=selected&&!data.videos.some(v=>v.sample_id===selected);absent.hidden=!missing;
 if(missing)absent.textContent='当前视频没有进入这一轮验证。下面显示的是本轮实际处理的视频。';
}
window.addEventListener('feedback-sample-change',updateSample);updateSample();
})();
