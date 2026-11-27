/* Read-only display routing. Real Dataset/Run IDs and the vendor graph stay intact. */
(()=>{
  'use strict';
  let route;
  try { route=location.pathname.split('/').map(decodeURIComponent); } catch { return; }
  if(route[1]!=='lineage'||!['dataset','job'].includes(route[2])||
     new URLSearchParams(location.search).get('raw')==='1')return;
  async function mount(){
    let config;
    try{
      const response=await fetch('/marquez-evidence-routes.json',{cache:'no-store'});
      if(!response.ok)return;
      config=await response.json();
    }catch{return;}
    const target=config?.schema_version===1?config.routes?.[route[3]]:null;
    // Only explicitly configured local servers; never substitute another batch.
    if(!target||!/^http:\/\/127\.0\.0\.1:\d{2,5}$/.test(target.review_origin)||
       document.getElementById('pipeline-evidence-view'))return;
    const shell=document.createElement('div');shell.id='pipeline-evidence-view';
    Object.assign(shell.style,{position:'fixed',inset:'0',zIndex:'10000',background:'#f3f7fa'});
    const frame=document.createElement('iframe');frame.title='数据管线 · 规范命名与血缘回查';
    frame.src=target.review_origin+'/lineage?node='+encodeURIComponent(route[4]||'');
    frame.style.cssText='border:0;width:100%;height:100%;display:block';
    shell.append(frame);document.body.append(shell);
    const back=document.createElement('a');back.textContent='查看原始技术图（保留完整 ID）';
    const url=new URL(location.href);url.searchParams.set('raw','1');back.href=url.href;
    back.style.cssText='position:fixed;right:14px;bottom:8px;padding:4px 9px;background:#fff;color:#456;font:11px sans-serif;z-index:10001';
    document.body.append(back);
  }
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',mount,{once:true});else mount();
})();
