const {test}=require('node:test');
const assert=require('node:assert/strict');
const {create}=require('../dcc-records.js');
function setup(handler){
  const values=new Map([['hm_auth_session','private-session']]);const calls=[],states=[];
  const storage={getItem:k=>values.get(k)||null,setItem:(k,v)=>values.set(k,v),removeItem:k=>values.delete(k)};
  const response=d=>({ok:true,status:200,json:async()=>d,text:async()=>JSON.stringify(d)});
  const fetch=async(url,opts)=>{calls.push({url,opts});if(url.includes('/refresh'))return response({access_token:'verified-access'});return handler?handler(url,opts,response):response({email:'real@example.com'});};
  return {bridge:create({storage,fetch,api:'https://dave.invalid',status:m=>states.push(m)}),values,calls,states,response};
}
test('connect authenticates and checks actual records coverage',async()=>{
 const s=setup();await s.bridge.connect();assert.match(s.calls[1].url,/records\/status$/);
 assert.equal(s.calls[1].opts.headers.Authorization,'Bearer verified-access');
 assert.equal(s.calls[0].opts.body,'{}');
});
test('existing Scanner session enables connection, explicit disconnect persists',()=>{
 const s=setup();assert.equal(s.bridge.enabled(),true);s.bridge.disconnect();
 const storage={getItem:k=>s.values.get(k)||null,setItem:(k,v)=>s.values.set(k,v),removeItem:k=>s.values.delete(k)};
 assert.equal(create({storage,fetch:()=>{},api:'https://dave.invalid'}).enabled(),false);
});
test('request uses current server mapping not browser sheet/email',async()=>{
 const s=setup();await s.bridge.connect();s.bridge.select('lin-1');
 await s.bridge.request({question:'history',herdmate_sheet_id:'old-sheet',google_user_email:'claimed@example.com'});
 const body=JSON.parse(s.calls.at(-1).opts.body);assert.equal(body.records_mode,'dcc21');assert.equal(body.animal_lin,'lin-1');
 assert.equal(body.herdmate_sheet_id,null);assert.equal(body.google_user_email,null);
});
test('no session prevents any records request',async()=>{
 const s=setup();s.values.delete('hm_auth_session');await assert.rejects(s.bridge.connect(),/Sign in/);assert.equal(s.calls.length,0);
});
test('records error never falls back to general model answer',async()=>{
 const s=setup((url,opts,response)=>url.endsWith('/status')?response({email:'a'}):{ok:false,status:403,text:async()=>JSON.stringify({detail:'No permission'})});
 await s.bridge.connect();await assert.rejects(s.bridge.request({question:'history'}),/No permission/);assert.equal(s.calls.filter(c=>c.url.endsWith('/vet/ask')).length,1);
});
test('disconnect clears selected animal and prevents old sheet fallback',async()=>{
 const s=setup();await s.bridge.connect();s.bridge.select('lin-1');s.bridge.disconnect();await s.bridge.request({question:'general',herdmate_sheet_id:'old'});
 const b=JSON.parse(s.calls.at(-1).opts.body);assert.equal(b.herdmate_sheet_id,null);assert.equal(b.records_mode,undefined);
});
test('account switch discards in-flight private reply',async()=>{
 let release;const s=setup((url,opts,response)=>url.endsWith('/status')?response({email:'a'}):new Promise(r=>{release=()=>r(response({answer:'private'}));}));
 await s.bridge.connect();const pending=s.bridge.request({question:'history'});await new Promise(r=>setImmediate(r));
 s.values.set('hm_auth_session','other-session');s.bridge.accountChanged();release();await assert.rejects(pending,/Account changed/);
});
