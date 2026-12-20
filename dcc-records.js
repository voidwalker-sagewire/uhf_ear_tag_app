/* Private DCC records bridge for the standalone Scanner Dave page. */
(function (root) {
  'use strict';
  function create(options) {
    var storage = options.storage, fetcher = options.fetch, api = options.api;
    var preference = storage.getItem('dave_dcc_enabled');
    var enabled = preference === '1' || (preference !== '0' && !!storage.getItem('hm_auth_session'));
    var selected = null, epoch = 0;
    function status(message) { if (options.status) options.status(message); }
    function reset() { selected = null; epoch++; if (options.reset) options.reset(); }
    async function token() {
      var session = storage.getItem('hm_auth_session');
      if (!session) throw new Error('Sign in at the Scanner first, then return here and connect DCC 2.1.');
      var r = await fetcher('https://scout-auth.herdmate.ag/scout/auth/refresh', {
        method: 'POST', headers: {'Content-Type':'application/json', Authorization:'Bearer '+session},
        body: JSON.stringify({})
      });
      var d = await r.json();
      if (!r.ok || !d.access_token) throw new Error('Google sign-in needs attention. Sign in at the Scanner again.');
      if (storage.getItem('hm_auth_session') !== session) throw new Error('Account changed. Connect DCC again.');
      return d.access_token;
    }
    async function authenticated(path, body) {
      var before = epoch, session = storage.getItem('hm_auth_session');
      var access = await token();
      if (before !== epoch) throw new Error('Records connection changed. Try again.');
      var opts = {method: body ? 'POST':'GET', cache:'no-store', headers:{Authorization:'Bearer '+access}};
      if (body) {opts.headers['Content-Type']='application/json';opts.body=JSON.stringify(body);}
      var r = await fetcher(api + path, opts);
      // Never render a delayed response after disconnect or account switch.
      var text = await r.text(), data;
      if (before !== epoch || storage.getItem('hm_auth_session') !== session) throw new Error('Account changed. Previous animal data was discarded.');
      try { data = JSON.parse(text); } catch (_) { throw new Error('DCC connection returned an unreadable response.'); }
      if (!r.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'DCC records could not be loaded.');
      return {ok:true,status:r.status,json:async function(){return data;}};
    }
    return {
      enabled:function(){return enabled;},
      connect:async function(){
        reset(); enabled=true; storage.setItem('dave_dcc_enabled','1');
        status('Checking DCC 2.1 access…');
        try {
          var r=await authenticated('/vet/records/status'), d=await r.json();
          status('Connected to DCC 2.1 • read only • treatments + weights • '+d.email);
          return d;
        } catch(e) { status('DCC not connected: '+e.message); throw e; }
      },
      disconnect:function(){enabled=false;storage.setItem('dave_dcc_enabled','0');reset();status('DCC records disconnected. General Dave questions only.');},
      accountChanged:function(){reset();status('Account changed. Connect DCC 2.1 again.');},
      select:function(lin){selected=lin;if(options.reset)options.reset();status('Animal selected. Ask your question again.');},
      request:async function(body){
        if (!enabled) {
          // Do not silently use an old browser-local spreadsheet with legacy
          // service-account lookup when this connection is disconnected.
          body.herdmate_sheet_id=null;
          return fetcher(api+'/vet/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
        }
        body.records_mode='dcc21'; body.animal_lin=selected;
        body.herdmate_sheet_id=null; body.google_user_email=null;
        try { return await authenticated('/vet/ask',body); }
        catch(e){status('DCC history unavailable: '+e.message);throw e;}
      },
      show:function(data){
        var info=data.records_status;
        if(!info)return;
        if(info.status==='found') {
          selected=info.animal.LIN;
          status('DCC 2.1 • Tag '+info.animal.EarTag+' • '+info.animal.AnimalType+' • '+info.counts.treatments+' treatment entries • '+info.counts.weights+' weight entries • read '+new Date(info.read_at).toLocaleString());
        } else { selected=null; status(info.message || 'No animal selected.'); }
        if(options.choices)options.choices(info.choices || []);
      }
    };
  }
  if(typeof module!=='undefined' && module.exports)module.exports={create:create};
  else root.DCCRecords={create:create};
})(typeof window!=='undefined'?window:globalThis);
