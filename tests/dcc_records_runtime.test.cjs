const {test}=require('node:test');
const assert=require('node:assert/strict');
const {create}=require('../dcc-records.js');
function setup(handler){
  const values=new Map([['hm_auth_session','private-session']]);const calls=[],states=[];
  const storage={getItem:k=>values.get(k)||null,setItem:(k,v)=>values.set(k,v),removeItem:k=>values.delete(k)};
  const response=d=>({ok:true,status:200,json:async()=>d,text:async()=>JSON.stringify(d)});
  const fetch=async(url,opts)=>{calls.push({url,opts});if(url.includes('/refresh'))return response({access_token:'verified-access'});return handler?handler(url,opts,response):response(url.endsWith('/vet/ask')?{records_status:{status:'found',animal:{LIN:'lin-1'}}}:{email:'real@example.com'});};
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


test('choosing a reused tag resumes the original photo question with clean history',async()=>{
 const values=new Map([['dave_auth_session','session']]);let resumed, resets=0;const statuses=[];
 const payload={answer:'Choose',records_status:{status:'clarification_required',message:'Choose animal',choices:[{LIN:'spring-149'}]}};
 const bridge=create({storage:{getItem:k=>values.get(k)||null,setItem:(k,v)=>values.set(k,v),removeItem:k=>values.delete(k)},api:'https://dave.invalid',
  fetch:async url=>({ok:true,status:200,json:async()=>({access_token:'access'}),text:async()=>JSON.stringify(payload)}),status:m=>statuses.push(m),animalStatus:()=>{},reset:()=>resets++,resume:b=>resumed=b});
 const body={question:'What is recorded for calf 149?',image_base64:'synthetic-photo',image_type:'image/jpeg',pasture:'Barn',conversation_history:[{role:'assistant',content:'old animal'}]};
 const r=await bridge.request(body);bridge.show(await r.json());
 bridge.select('not-one-of-the-choices');assert.equal(resumed,undefined);
 bridge.select('spring-149');assert.equal(resets,1);assert.equal(resumed.question,body.question);assert.equal(resumed.image_base64,'synthetic-photo');assert.equal(resumed.pasture,'Barn');assert.equal(resumed.animal_lin,'spring-149');assert.deepEqual(resumed.conversation_history,[]);
 assert.ok(statuses.at(-1).includes('Connected'));
});

test('disconnect forgets a pending question and its photo',async()=>{
 let resumed=false;const values=new Map([['hm_auth_session','session']]);
 const bridge=create({storage:{getItem:k=>values.get(k)||null,setItem:(k,v)=>values.set(k,v)},api:'https://dave.invalid',resume:()=>resumed=true,
 fetch:async url=>({ok:true,status:200,json:async()=>({access_token:'access'}),text:async()=>JSON.stringify({records_status:{status:'clarification_required',choices:[{LIN:'one'}]}})})});
 await bridge.request({question:'photo question',image_base64:'private-photo'});bridge.disconnect();bridge.select('one');assert.equal(resumed,false);
});

test('a successful HTTP reply without records evidence cannot masquerade as a connection',async()=>{
 const s=setup((url,opts,response)=>response({answer:'General answer only'}));
 await assert.rejects(s.bridge.request({question:'records'}),/did not include DCC records status/);
 assert.match(s.states.at(-1),/unavailable/);
});

test('primary display uses four UHF digits and preserves the separate ear tag',()=>{
 const {animalLabel}=require('../dcc-records.js');
 assert.equal(animalLabel({UHFNumber:'740086010000353',EarTag:'149'}),'UHF 0353 • ear tag 149');
 assert.equal(animalLabel({UHFNumber:'740086010000149',EarTag:'149'}),'UHF 0149 • ear tag 149');
 assert.equal(animalLabel({EarTag:'83'}),'Ear tag 83');
});
test('successful selection reports UHF identity first without changing the LIN',async()=>{
 const values=new Map([['hm_auth_session','session']]);let status='';
 const bridge=create({storage:{getItem:k=>values.get(k)||null},api:'https://dave.invalid',animalStatus:m=>status=m,
 fetch:async()=>({ok:true,status:200,json:async()=>({access_token:'token'}),text:async()=>JSON.stringify({records_status:{status:'found'}})})});
 bridge.show({records_status:{status:'found',animal:{LIN:'selected-lin',UHFNumber:'740086010000353',EarTag:'149',AnimalType:'Heifer'},counts:{treatments:6,weights:1},read_at:'2026-12-22T00:00:00Z'}});
 assert.ok(status.startsWith('Selected: UHF 0353 • ear tag 149'));
 let body={question:'history'};await bridge.request(body);assert.equal(body.animal_lin,'selected-lin');
});
