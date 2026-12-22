/* Private DCC records bridge for the standalone Scanner Dave page. */
(function (root) {
  'use strict';
  function create(options) {
    var storage = options.storage, fetcher = options.fetch, api = options.api;
    var preference = storage.getItem('dave_dcc_enabled');
    var enabled = preference === '1' || (preference !== '0' && !!(storage.getItem('dave_auth_session') || storage.getItem('hm_auth_session')));
    var selected = null, epoch = 0, pending = null, lastChoices = [];
    function status(message) { if (options.status) options.status(message); }
    function animalStatus(message) { if(options.animalStatus)options.animalStatus(message);else status(message); }
    function connection(connected) { if(options.connection)options.connection(connected); }
    function reset() { selected = null; pending = null; lastChoices = []; epoch++; if (options.reset) options.reset(); }
    function signInError(message) { var error=new Error(message);error.code='DCC_SIGN_IN_REQUIRED';return error; }
    function currentSession() { return storage.getItem('dave_auth_session') || storage.getItem('hm_auth_session'); }
    async function token() {
      var session = currentSession();
      if (!session) throw signInError('Use Sign in for DCC records in this window. Choose the Google account that can open the current DCC 2.1 workbook.');
      var r = await fetcher('https://scout-auth.herdmate.ag/scout/auth/refresh', {
        method: 'POST', headers: {'Content-Type':'application/json', Authorization:'Bearer '+session},
        body: JSON.stringify({})
      });
      var d = await r.json();
      if (!r.ok || !d.access_token) throw signInError('Google sign-in needs attention. Use Sign in for DCC records in this window.');
      if (currentSession() !== session) throw new Error('Account changed. Connect DCC again.');
      return d.access_token;
    }
    async function authenticated(path, body) {
      var before = epoch, session = currentSession();
      var access = await token();
      if (before !== epoch) throw new Error('Records connection changed. Try again.');
      var opts = {method: body ? 'POST':'GET', cache:'no-store', headers:{Authorization:'Bearer '+access}};
      if (body) {opts.headers['Content-Type']='application/json';opts.body=JSON.stringify(body);}
      var r = await fetcher(api + path, opts);
      // Never render a delayed response after disconnect or account switch.
      var text = await r.text(), data;
      if (before !== epoch || currentSession() !== session) throw new Error('Account changed. Previous animal data was discarded.');
      try { data = JSON.parse(text); } catch (_) { throw new Error('DCC connection returned an unreadable response.'); }
      if (!r.ok) {
        var message=typeof data.detail === 'string' ? data.detail : 'DCC records could not be loaded.';
        if(r.status===403)message+=' Choose the Google account that can open the current DCC 2.1 workbook using Sign in for DCC records.';
        var error=new Error(message);error.code=r.status===403?'DCC_ACCESS_DENIED':'DCC_RECORDS_ERROR';error.status=r.status;throw error;
      }
      return {ok:true,status:r.status,json:async function(){return data;}};
    }
    return {
      enabled:function(){return enabled;},
      connect:async function(){
        reset(); enabled=true; storage.setItem('dave_dcc_enabled','1');
        connection(false); status('Checking DCC 2.1 access…');
        try {
          var r=await authenticated('/vet/records/status'), d=await r.json();
          connection(true); status('Connected to DCC 2.1 • read only • treatments + weights • '+d.email);
          return d;
        } catch(e) { connection(false); status('DCC not connected: '+e.message); throw e; }
      },
      disconnect:function(){enabled=false;storage.setItem('dave_dcc_enabled','0');reset();connection(false);status('DCC records disconnected. General Dave questions only.');},
      accountChanged:function(key){if(key==='hm_auth_session'||key==='hm_user_email'){storage.removeItem('dave_auth_session');storage.removeItem('dave_user_email');}reset();connection(false);status('Account changed. Connect DCC 2.1 again.');},
      select:function(lin){
        if(pending && !lastChoices.some(function(a){return a.LIN===lin;}))return;
        var resume=pending;pending=null;lastChoices=[];selected=lin;
        if(options.reset)options.reset();
        animalStatus(resume && options.resume ? 'Loading selected animal’s records…' : 'Animal selected. Ask your question again.');
        if(resume && options.resume)options.resume(Object.assign({},resume,{conversation_history:[],animal_lin:lin}));
      },
      request:async function(body){
        if (!enabled) {
          // Do not silently use an old browser-local spreadsheet with legacy
          // service-account lookup when this connection is disconnected.
          body.herdmate_sheet_id=null;
          return fetcher(api+'/vet/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
        }
        body.records_mode='dcc21'; body.animal_lin=selected;
        body.herdmate_sheet_id=null; body.google_user_email=null;
        try {
          var r=await authenticated('/vet/ask',body), data=await r.json();
          if(!data.records_status)throw new Error('The response did not include DCC records status. Reconnect records before continuing.');
          connection(true);status('Connected to DCC 2.1 • read only • treatments + weights');
          lastChoices=data.records_status.choices || [];
          pending=lastChoices.length ? Object.assign({},body,{conversation_history:[]}) : null;
          return r;
        }
        catch(e){pending=null;lastChoices=[];connection(false);status('DCC history unavailable: '+e.message);throw e;}
      },
      show:function(data){
        var info=data.records_status;
        if(!info)return;
        if(info.status==='found') {
          selected=info.animal.LIN;
          animalStatus('Selected: '+animalLabel(info.animal)+' • '+info.animal.AnimalType+' • '+info.counts.treatments+' treatment entries • '+info.counts.weights+' weight entries • read '+new Date(info.read_at).toLocaleString());
        } else { selected=null; animalStatus(info.message || 'No animal selected.'); }
        if(options.choices)options.choices(info.choices || []);
      }
    };
  }
  function animalLabel(animal){
    var uhf=String(animal.UHFNumber || '').trim(), ear=String(animal.EarTag || '');
    return uhf.length>=4 ? 'UHF '+uhf.slice(-4)+(ear ? ' • ear tag '+ear : '') : (ear ? 'Ear tag '+ear : 'LIN '+animal.LIN);
  }
  if(typeof module!=='undefined' && module.exports)module.exports={create:create,animalLabel:animalLabel};
  else root.DCCRecords={create:create,animalLabel:animalLabel};
})(typeof window!=='undefined'?window:globalThis);


