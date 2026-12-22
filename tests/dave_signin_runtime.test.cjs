const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const {create}=require('../dcc-records.js');
const source=fs.readFileSync(path.join(__dirname,'..','index.html'),'utf8');
function section(start,end){const a=source.indexOf(start);assert.notEqual(a,-1);const b=source.indexOf(end,a);assert.notEqual(b,-1);return source.slice(a,b);}
function setup(search='') {
  const local=new Map(),session=new Map(),calls={signin:0,refresh:0,tenant:0,return:[]};
  const store=m=>({getItem:k=>m.get(k)||null,setItem:(k,v)=>m.set(k,v),removeItem:k=>m.delete(k)});
  const c=vm.createContext({URLSearchParams,Promise,Date,localStorage:store(local),sessionStorage:store(session),
    window:{location:{search,replace:u=>calls.return.push(u)},history:{replaceState(){}},signIn:()=>calls.signin++},
    document:{title:'Scanner'},debugLog(){},showToast(){},resolveGatewayTenant:()=>{calls.tenant++;return Promise.resolve();},
    silentRefresh:()=>calls.refresh++,exchangeCodeForToken(){},onboardingAccountEpoch:0,gatewayTenantMode:true,AUTH_SERVER:'https://auth.invalid'});
  return {c,local,session,calls};
}
function boot(c){vm.runInContext(section('/* Runs immediately when the page loads. */ (function checkAuthOnLoad() {','  window.openMySheet='),c);}
function afterSignin(c){vm.runInContext(section('  function onSignedIn()', '  function resolveGatewayTenant()'),c);return c.onSignedIn();}

test('Dave starts account selection in its own window even with another saved email',()=>{
 const s=setup('?return_to=dave');s.local.set('hm_user_email','previous@example.com');boot(s.c);
 assert.equal(s.calls.signin,1);assert.equal(s.calls.refresh,0);assert.ok(Number(s.session.get('hm_return_to_dave_v1'))>0);
});
test('Google callback saves private session before returning to Dave, without altering Scanner tenant',async()=>{
 const s=setup('?code=example-code&state=expected');s.local.set('hm_auth_session','scanner-dcc-session');s.local.set('hm_user_email','scanner@example.com');s.session.set('hm_return_to_dave_v1',Date.now().toString());
 s.session.set('hm_oauth_state','expected');s.session.set('hm_oauth_verifier','v'.repeat(64));
 s.c.fetch=async()=>({ok:true,json:async()=>({session_token:'private-session',access_token:'google-access',email:'owner@example.com'})});
 vm.runInContext(section('  function clearDaveDeviceSession()', '  function resolveGatewayTenant()'),s.c);
 vm.runInContext(section('  function exchangeCodeForToken(', '  var tokenRefreshPromise ='),s.c);
 s.c.exchangeCodeForToken('example-code');await new Promise(setImmediate);
 assert.equal(s.local.get('dave_auth_session'),'private-session');assert.equal(s.local.get('dave_user_email'),'owner@example.com');
 assert.equal(s.local.get('hm_auth_session'),'scanner-dcc-session');assert.equal(s.local.get('hm_user_email'),'scanner@example.com');
 assert.deepEqual(s.calls.return,['/dcc-vet.html?dcc_signed_in=1']);assert.equal(s.calls.tenant,0);
 assert.equal(s.session.has('hm_return_to_dave_v1'),false);
 assert.ok(!s.calls.return[0].includes('private-session'));assert.ok(!s.calls.return[0].includes('google-access'));
});
test('ordinary Scanner sign-in still resolves the verified tenant',async()=>{
 const s=setup();await afterSignin(s.c);assert.equal(s.calls.tenant,1);assert.equal(s.calls.return.length,0);
});
test('expired or malformed Dave return state cannot hijack a later Scanner login',async()=>{
 for(const value of ['not-a-date',String(Date.now()-11*60*1000),String(Date.now()+60000)]){
  const s=setup();s.session.set('hm_return_to_dave_v1',value);
  vm.runInContext(section('  function clearDaveDeviceSession()', '  function resolveGatewayTenant()'),s.c);
  assert.equal(s.c.finishDaveSignIn({}),false);await s.c.onSignedIn();
  assert.equal(s.calls.tenant,1);assert.equal(s.calls.return.length,0);assert.equal(s.session.has('hm_return_to_dave_v1'),false);
 }
});
test('unrecognized return URL never causes sign-in or an external redirect',()=>{
 const s=setup('?return_to=https%3A%2F%2Fexternal.invalid');boot(s.c);
 assert.equal(s.calls.signin,0);assert.equal(s.session.has('hm_return_to_dave_v1'),false);
});
test('a Gateway session in another browser store cannot be borrowed by Dave',async()=>{
 const gateway=new Map([['hm_auth_session','other-browser-session']]),dave=new Map();let requests=0;
 const bridge=create({storage:{getItem:k=>dave.get(k)||null,setItem:(k,v)=>dave.set(k,v)},fetch:()=>{requests++;},api:'https://dave.invalid'});
 await assert.rejects(bridge.connect(),e=>e.code==='DCC_SIGN_IN_REQUIRED');assert.equal(requests,0);assert.ok(gateway.has('hm_auth_session'));
});
test('Google workbook permission denial remains access-denied and does not fall back',async()=>{
 const values=new Map([['hm_auth_session','session']]);let calls=0;
 const bridge=create({storage:{getItem:k=>values.get(k)||null,setItem:(k,v)=>values.set(k,v)},api:'https://dave.invalid',
  fetch:async url=>{calls++;return url.includes('/refresh')?{ok:true,json:async()=>({access_token:'verified-google-token'})}:
    {ok:false,status:403,text:async()=>JSON.stringify({detail:'This account cannot read the configured DCC workbook.'})};}});
 await assert.rejects(bridge.connect(),e=>e.code==='DCC_ACCESS_DENIED' && /Google account/.test(e.message));assert.equal(calls,2);
});
test('Dave uses its own record session without replacing the Scanner session',async()=>{
 const values=new Map([['hm_auth_session','scanner-session'],['dave_auth_session','dave-session']]);let used;
 const bridge=create({storage:{getItem:k=>values.get(k)||null,setItem:(k,v)=>values.set(k,v)},api:'https://dave.invalid',
  fetch:async(url,options)=>{if(url.includes('/refresh')){used=options.headers.Authorization;return {ok:true,json:async()=>({access_token:'dave-access'})};}
    return {ok:true,status:200,text:async()=>JSON.stringify({email:'record-owner@example.com'})};}});
 await bridge.connect();assert.equal(used,'Bearer dave-session');assert.equal(values.get('hm_auth_session'),'scanner-session');
});
test('Scanner sign-out invalidates the stored Dave session and selected data',()=>{
 const values=new Map([['hm_auth_session','scanner-session'],['dave_auth_session','dave-session'],['dave_user_email','owner@example.com']]);let clears=0;
 const bridge=create({storage:{getItem:k=>values.get(k)||null,setItem:(k,v)=>values.set(k,v),removeItem:k=>values.delete(k)},api:'https://dave.invalid',reset:()=>clears++});
 bridge.accountChanged('hm_auth_session');assert.equal(values.has('dave_auth_session'),false);assert.equal(values.has('dave_user_email'),false);assert.equal(clears,1);
 assert.match(source.slice(source.indexOf('  window.signOut='),source.indexOf('  function clearDaveDeviceSession()')),/clearDaveDeviceSession\(\)/);
});
test('Dave sign-in uses same-window navigation and errors do not claim a network cause',()=>{
 const page=fs.readFileSync(path.join(__dirname,'..','vet.html'),'utf8');
 assert.match(page,/window\.signInDCC=function\(\)\{window\.location\.assign\('\/\?return_to=dave'\)/);
 assert.ok(!page.includes('this is a network / connection problem, not the server'));
 assert.match(page,/REQUEST STOPPED/);assert.match(page,/dcc-records\.js\?v=2/);
});
test('fresh records entry always checks access and shows its own build',()=>{
 const page=fs.readFileSync(path.join(__dirname,'..','dcc-vet.html'),'utf8');
 assert.match(page,/records-5/);assert.match(page,/dcc-records\.js\?v=5/);assert.match(page,/\n  window\.connectDCC\(\);/);
 assert.match(source,/window\.location\.replace\('\/dcc-vet\.html\?dcc_signed_in=1'\)/);
});

