// Unit test of routing with a fake DOM; no browser and no network/model calls.
const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const root=path.resolve(__dirname,'..');
const script=fs.readFileSync(path.join(root,'scripts/deploy/marquez-evidence-view.js'),'utf8');
const defaultRoutes=JSON.parse(fs.readFileSync(path.join(root,'scripts/deploy/marquez-evidence-routes.json'),'utf8'));
const fixture={schema_version:1,routes:{wfzf_fixture_batch:{review_origin:'http://127.0.0.1:18113'}}};
async function route(ns,search='',cfg=defaultRoutes){
  const children=[];let calls=0;
  const element=tag=>({tag,style:{},children:[],append(...items){this.children.push(...items)}});
  const location=new URL('http://127.0.0.1:13000/lineage/dataset/'+encodeURIComponent(ns)+'/quality_example'+search);
  vm.runInNewContext(script,{location,URL,URLSearchParams,decodeURIComponent,encodeURIComponent,
    document:{readyState:'complete',getElementById:()=>null,createElement:element,body:{append(...x){children.push(...x)}}},
    fetch:async()=>{calls++;return {ok:true,json:async()=>cfg}}});
  await new Promise(resolve=>setImmediate(resolve));
  return {children,calls};
}
(async()=>{
 assert.equal(defaultRoutes.schema_version,1);
 assert.deepEqual(defaultRoutes.routes,{});
 assert.equal((await route('any_batch')).children.length,0);
 for(const [ns,target]of Object.entries(fixture.routes)){
   const result=await route(ns,'',fixture);
   assert.equal(result.children[0].children[0].src,target.review_origin+'/lineage?node=quality_example');
   assert.equal(new URL(result.children[1].href).searchParams.get('raw'),'1');
   assert.equal(decodeURIComponent(new URL(result.children[1].href).pathname).split('/')[3],ns);
 }
 assert.equal((await route('unregistered_history','',fixture)).children.length,0);
 const raw=await route(Object.keys(fixture.routes)[0],'?raw=1',fixture);assert.equal(raw.children.length,0);assert.equal(raw.calls,0);
 assert.equal((await route('unsafe','',{schema_version:1,routes:{unsafe:{review_origin:'https://example.com'}}})).children.length,0);
 assert.equal((await route('malformed','',{})).children.length,0);
 console.log('default routes empty; generic routing checks passed');
})().catch(error=>{console.error(error);process.exitCode=1});
