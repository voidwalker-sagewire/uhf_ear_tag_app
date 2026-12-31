const {test}=require('node:test');
const assert=require('node:assert/strict');
const vm=require('node:vm');
const fs=require('node:fs');
const path=require('node:path');
const {scanner,section,tick}=require('./helpers/scanner.cjs');

const epc='740086010000414';
const otherEpc='740086010000415';
const active={tag:'00414',uhf:'740 086 010 000 414',status:' Active ',source:'Ranch Tracker'};
const sold={tag:'00414',uhf:epc,status:'Sold',source:'Calf Tracker'};

test('one active full EPC match wins over historical rows regardless of source order',()=>{
  const c=scanner();
  for(const records of [[sold,active],[active,sold]]){
    const r={tag:epc};
    c.applyAnimalMatch(records,r);
    assert.equal(r.animal,active);
    assert.equal(r.animalLookupState,'active');
    assert.equal(r.animal.uhf,active.uhf);
  }
});

test('only exact full electronic identifiers link; reused visual numbers never do',()=>{
  const c=scanner();
  const r={tag:epc};
  c.applyAnimalMatch([
    {tag:'00414',uhf:'',status:'Active'},
    {tag:epc,uhf:otherEpc,status:'Active'},
    {tag:'414',uhf:'0414',status:'Active'},
    {tag:'414',uhf:'',status:'Sold'}
  ],r);
  assert.equal(r.animal,null);
  assert.equal(r.animalLookupState,'unlinked');
  assert.equal(r.animalLookupError,null);
});

test('inactive, blank status and conflicting active EPCs cannot return an animal card',()=>{
  const c=scanner();
  for(const status of ['Sold','Dead','Culled','Inactive - Sold','Inactive - Dead','MIA','Still Born','Inactive']){
    const r={tag:epc};
    c.applyAnimalMatch([{...active,status}],r);
    assert.equal(r.animal,null,status);
    assert.equal(r.animalLookupState,'inactive',status);
  }
  for(const status of [undefined,'','  ']){
    const r={tag:epc};
    c.applyAnimalMatch([{...active,status}],r);
    assert.equal(r.animal,null);
    assert.equal(r.animalLookupState,'status-unknown');
  }
  const ambiguous={tag:epc};
  c.applyAnimalMatch([active,{...active,tag:'999',source:'Calf Tracker'},sold],ambiguous);
  assert.equal(ambiguous.animal,null);
  assert.equal(ambiguous.animalLookupState,'ambiguous');
  assert.match(c.animalReviewText(ambiguous)[0],/Multiple active/);
});

function countUI(extra={}){
  const elements={};
  const get=id=>elements[id]||(elements[id]={className:'',value:'',textContent:'',style:{},focus(){}});
  let alerts=0;
  const c=scanner({document:{getElementById:get},playHeadCountComplete(){alerts++;},...extra});
  vm.runInContext(section('  function updateHeadcountBanner(){','  // BOVINE BEACON'),c);
  return {c,get,alerts:()=>alerts};
}

test('pasture target counts verified active animals, never raw, pending, inactive or ambiguous observations',()=>{
  const {c,get,alerts}=countUI();
  get('targetInput').value='2';
  const rows=[
    {tag:epc,pasture:'Barn',readCount:13},
    {tag:otherEpc,pasture:'Barn',readCount:8},
    {tag:'740086010000416',pasture:'Barn',readCount:1},
    {tag:'740086010000417',pasture:'Barn',readCount:1},
    {tag:'740086010000418',pasture:'Other',readCount:1},
    {tag:'740086010000419',pasture:'Barn',readCount:1},
    {tag:'740086010000420',pasture:'Barn',readCount:1}
  ];
  rows.forEach(r=>{c.uniqueTags[r.tag+'__'+r.pasture]=r;});
  c.applyAnimalMatch([active],rows[0]);
  c.applyAnimalMatch([{tag:'415',uhf:otherEpc,status:'Sold'}],rows[1]);
  c.applyAnimalMatch([],rows[2]);
  c.applyAnimalMatch([{tag:'418',uhf:rows[4].tag,status:'ACTIVE'}],rows[4]);
  c.applyAnimalMatch([{tag:'419',uhf:rows[5].tag,status:'Active'},{tag:'420',uhf:rows[5].tag,status:'Active'}],rows[5]);
  rows[6].animal=null;rows[6].animalLookupState='error';rows[6].animalLookupError='network';
  c.updateHeadcountBanner();
  assert.equal(get('headcountNum').textContent,1);
  assert.equal(get('headcountVerification').textContent,'Tags scanned: 6 · Checking: 1 · Review: 4');
  assert.equal(get('completeBadge').style.display,'none');
  assert.equal(alerts(),0);
  c.applyAnimalMatch([{tag:'417',uhf:rows[3].tag,status:'active'}],rows[3]);
  c.updateHeadcountBanner();
  assert.equal(get('headcountNum').textContent,2);
  assert.equal(get('completeBadge').style.display,'inline-block');
  assert.equal(alerts(),1);
  assert.equal(Object.keys(c.uniqueTags).length,7);
  assert.equal(rows[0].readCount,13);
});

test('restored scans are rechecked against a fresh roster without writing or counting stale status',async()=>{
  const first=scanner({accessToken:null});
  first.processHCTag(epc);
  first.processHCTag(otherEpc);
  first.applyAnimalMatch([active],first.uniqueTags[epc+'__Barn']);
  first.saveHeadCountSession();
  const saved=first.localStorage.getItem(first.headCountSessionKey());
  let requests=0,writes=0;
  const {c,get}=countUI({fetchWithAuthRetry:async()=>{requests++;return {ok:true,json:async()=>({sheets:[]})};}});
  c.localStorage.setItem(c.headCountSessionKey(),saved);
  c.loadTab=async()=>[];
  c.loadRanchTracker=async()=>[{...active,status:'Sold'},{tag:'415',uhf:otherEpc,status:'Active'}];
  c.writeToSheet=()=>{writes++;throw Error('lookup must not write');};
  assert.equal(c.restoreHeadCountSession(),true);
  c.updateHeadcountBanner();
  assert.equal(get('headcountNum').textContent,0);
  assert.equal(get('headcountVerification').textContent,'Tags scanned: 2 · Checking: 2 · Review: 0');
  c.verifyRestoredHeadCount();
  await tick();
  c.updateHeadcountBanner();
  assert.equal(c.uniqueTags[epc+'__Barn'].animalLookupState,'inactive');
  assert.equal(get('headcountNum').textContent,1);
  assert.equal(get('headcountVerification').textContent,'Tags scanned: 2 · Checking: 0 · Review: 1');
  assert.equal(requests,1);
  assert.equal(writes,0);
  assert.equal(c.localStorage.getItem(c.headCountSessionKey()),saved);
});

test('disabled lookup still captures, queues and displays the raw tag without verifying it',async()=>{
  const {c,get}=countUI({accessToken:null,operationFeatures:{animal_lookup:false}});
  c.processHCTag(epc);
  c.updateHeadcountBanner();
  assert.equal(c.queueLoad()[0].record.tag,epc);
  assert.equal(c.uniqueTags[epc+'__Barn'].animalLookupState,'unavailable');
  assert.equal(get('headcountNum').textContent,0);
  assert.equal(get('headcountVerification').textContent,'Tags scanned: 1 · Checking: 0 · Review: 1');
  vm.runInContext(section('  // EXPORTS','  function dl('),c);
  assert.equal(c.getRows([epc+'__Barn'])[1][1],epc);
});

test('generated Gateway entry point contains the identical scanner implementation',()=>{
  const root=path.join(__dirname,'..');
  const index=fs.readFileSync(path.join(root,'index.html'),'utf8');
  const gateway=fs.readFileSync(path.join(root,'gateway.html'),'utf8');
  assert.equal(gateway,index.replace('<head>','<head>\n<meta name="reaper-scout-route" content="gateway-rs-tx-007">'));
});
