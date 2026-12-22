"""Rendered Chromium regression checks; synthetic records, no server/model calls.
Run: python tests/dcc_mobile_browser.py (Python Playwright + Chromium required).
"""
import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
CHOICES = [
    {'LIN':'fixture-cow','EarTag':'149','AnimalType':'Cow','BirthDate':'2015-03-07','UHFNumber':'','Status':'Active'},
    {'LIN':'fixture-purchased','EarTag':'149','AnimalType':'Heifer','Origin':'Purchased','UHFNumber':'fixture000149','Status':'Active'},
    {'LIN':'fixture-spring','EarTag':'149','AnimalType':'Heifer','BirthDate':'2026-03-27','UHFNumber':'fixture000353','Status':'Active'},
]
END = 'END OF SAVED TREATMENT HISTORY'

def scenario(browser, width, height, signed_in=True):
    context = browser.new_context(viewport={'width':width,'height':height}, is_mobile=True, has_touch=True, device_scale_factor=1)
    page = context.new_page()
    errors, requests = [], []
    page.on('pageerror',lambda e:errors.append(str(e)))
    if signed_in:
        page.add_init_script("localStorage.setItem('dave_auth_session','fixture-device-session');localStorage.setItem('dave_user_email','fixture@example.invalid');")
    def route(r):
        url = r.request.url
        if url.startswith('https://scanner.herdmate.ag/dcc-vet.html'):
            r.fulfill(path=str(ROOT/'dcc-vet.html'),content_type='text/html');return
        if '/dcc-records.js' in url:
            r.fulfill(path=str(ROOT/'dcc-records.js'),content_type='application/javascript');return
        if '/refresh' in url:
            payload={'access_token':'fixture-token'}
        elif url.endswith('/vet/status'):
            payload={'vet_knowledge_docs':155}
        elif url.endswith('/vet/records/status'):
            payload={'email':'fixture@example.invalid','connected':True}
        elif url.endswith('/vet/ask'):
            body=r.request.post_data_json;requests.append(body)
            assert r.request.headers.get('authorization')=='Bearer fixture-token'
            if not body.get('animal_lin'):
                payload={'answer':'More than one animal matches. Choose the animal.', 'records_status':{'status':'clarification_required','message':'Choose the matching animal to continue your question.','choices':CHOICES}}
            else:
                assert body['animal_lin']=='fixture-spring'
                info={'status':'found','animal':CHOICES[2],'counts':{'treatments':6,'weights':1},'read_at':'2026-12-21T10:00:00Z'}
                ac={**info,'weights':[{'WeightLb':'540','WeighedAt':'12/10/2026'}],'coverage':'Synthetic saved rows; treatment and weight tables checked.'}
                payload={'answer':'Synthetic animal 149: Heifer, born 2026-03-27.\nLast recorded weight: 540 lb on 12/10/2026.\n'+ '\n'.join('Saved treatment %d: dated historical entry, not a recommendation.\nRecorded product and quantity: synthetic historical fields.\nRecorded route and site: synthetic historical fields.\nRecord review state: saved.\nNo injection plan is generated.'%i for i in range(1,7))+'\n'+END,'records_status':info,'animal_context':ac,'sources':[]}
        else:
            r.abort();return
        r.fulfill(status=200,content_type='application/json',body=json.dumps(payload))
    page.route('**/*',route)
    page.goto('https://scanner.herdmate.ag/dcc-vet.html')
    if signed_in:
        page.locator('#dccRecordStatus').filter(has_text='Connected to DCC').wait_for()
        assert not page.locator('#dccConnectionControls').evaluate('(e)=>e.open')
    else:
        page.locator('#dccRecordStatus').filter(has_text='DCC not connected').wait_for()
        assert page.locator('#dccConnectionControls').evaluate('(e)=>e.open')
    def bounds():
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), 'horizontal overflow'
        assert page.locator('.input-bar').evaluate('(e)=>getComputedStyle(e).position')=='static'
        assert page.locator('#questionInput').bounding_box()['width'] >= width-40
    bounds()
    if signed_in:
        page.locator('#questionInput').fill('What treatments and weights are recorded for calf 149?')
        page.locator('#askBtn').click()
        page.locator('.animal-choice').nth(2).wait_for()
        assert page.locator('.animal-choice').count()==3
        assert page.locator('.animal-choice').nth(2).inner_text().startswith('UHF 0353 • ear tag 149')
        assert 'Full UHF fixture000353' in page.locator('.animal-choice').nth(2).inner_text()
        assert 'Connected to DCC' in page.locator('#dccRecordStatus').inner_text()
        bounds()
        # Choices must be reachable in document flow, never overlaid by composer.
        panel=page.locator('#dccAnimalChoices').bounding_box()
        composer=page.locator('.input-bar').bounding_box()
        assert panel['y']+panel['height'] <= composer['y']
        for i in range(3):
            b=page.locator('.animal-choice').nth(i)
            b.scroll_into_view_if_needed()
            assert b.bounding_box()['height']>=48
        if width==360:page.screenshot(path='/tmp/dcc-mobile-choices.png',full_page=True)
        page.locator('.animal-choice').nth(2).click()
        page.locator('.msg.assistant .bubble').filter(has_text=END).wait_for()
        assert len(requests)==2, 'selection must resume without a second typed question'
        assert requests[1]['question']==requests[0]['question']
        assert requests[1]['conversation_history']==[]
        assert page.locator('.animal-choice').count()==0
        assert '6 treatment entries' in page.locator('#dccAnimalStatus').inner_text()
        assert page.locator('#dccAnimalStatus').inner_text().startswith('Selected: UHF 0353 • ear tag 149')
        assert '540 lb' in page.locator('#chatWrap').inner_text()
        # Scroll to the very last saved line and verify it is visible and unobscured.
        page.locator('.msg.assistant .bubble').evaluate("e=>{const end=document.createElement('span');end.id='testEnd';end.style.display='block';end.textContent=' LAST LINE';e.appendChild(end)}")
        page.locator('#testEnd').scroll_into_view_if_needed()
        end=page.locator('#testEnd').bounding_box()
        assert 0 <= end['y'] and end['y']+end['height'] <= height
        assert page.locator('#testEnd').evaluate('(e)=>{const b=e.getBoundingClientRect();return e.contains(document.elementFromPoint(b.x+2,b.y+2))}')
        bounds()
        if width==360:page.screenshot(path='/tmp/dcc-mobile-history.png')
    page.locator('#askBtn').scroll_into_view_if_needed()
    assert page.locator('#askBtn').is_visible()
    assert page.locator('#askBtn').bounding_box()['y']+52<=height
    # A keyboard-sized visual viewport must retain document scrolling.
    page.set_viewport_size({'width':width,'height':360})
    page.locator('#questionInput').focus()
    page.locator('#askBtn').scroll_into_view_if_needed()
    assert page.locator('#askBtn').bounding_box()['y']+52<=360
    bounds()
    assert not errors, errors
    print(json.dumps({'viewport':[width,height],'signed_in':signed_in,'record_requests':len(requests),'horizontal_overflow':False,'last_history_line_accessible':signed_in,'keyboard_height':360,'page_errors':errors}))
    context.close()

if __name__=='__main__':
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path=os.environ.get('DCC_TEST_CHROMIUM'),headless=True,args=['--no-sandbox'])
        for width,height in [(360,740),(390,844),(412,915),(768,1024)]:
            scenario(browser,width,height)
        scenario(browser,360,740,False)
        browser.close()
