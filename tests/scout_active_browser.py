"""Mobile browser regression with synthetic tenant, roster and upload responses."""
import json
import os
from pathlib import Path
from urllib.parse import unquote, urlparse
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
TAGS = [f"740086010000{i:03d}" for i in range(414, 419)]


def scenario(browser, width, height):
    context = browser.new_context(viewport={"width": width, "height": height},
                                  is_mobile=True, has_touch=True, device_scale_factor=1,
                                  permissions=[], accept_downloads=True)
    page = context.new_page()
    errors, writes = [], []
    changed = False
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.add_init_script("localStorage.setItem('hm_auth_session','fixture-session');localStorage.setItem('hm_user_email','fixture@example.invalid');")

    def route(r):
        url = r.request.url
        u = urlparse(url)
        cors = {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Methods": "GET, POST, PUT, OPTIONS",
                "Access-Control-Allow-Headers": "Authorization, Content-Type"}
        if r.request.method == "OPTIONS":
            return r.fulfill(status=204, headers=cors)
        if u.hostname == "scanner.herdmate.ag" and u.path == "/gateway.html":
            return r.fulfill(path=str(ROOT / "gateway.html"), content_type="text/html")
        if u.path == "/scout/auth/refresh":
            data = {"access_token": "fake-token"}
        elif u.path == "/reaper/api/v1/config":
            data = {"status": "ACTIVE", "operation": {"id": "test-op", "name": "Test ranch", "sheet_id": "fixture-sheet"},
                    "features": {"field_head_count": True, "animal_lookup": True}}
        elif u.hostname == "sheets.googleapis.com" and "fixture-sheet" in u.path:
            decoded = unquote(u.path)
            if r.request.method == "POST" and "HeadCounter" in decoded:
                writes.append(r.request.post_data_json["values"][0])
                data = {"updates": {"updatedRange": f"HeadCounter!A{len(writes)+1}:M{len(writes)+1}"}}
            elif "HeadCounter" in decoded:
                data = {"values": [["HCID"], *[[row[0]] for row in writes]]}
            elif "Animals!A:BZ" in decoded:
                data = {"values": [
                    ["Tag EPC", "Animal ID", "Printed Tag", "Status"],
                    [TAGS[0], "old", "414", "Sold"],
                    ["740 086 010 000 414", "current", "414", "Sold" if changed else "Active"],
                    [TAGS[1], "sold-only", "415", "Sold"],
                    [TAGS[2], "duplicate-a", "416", "Active"],
                    [TAGS[2], "duplicate-b", "999", "Active"],
                    [TAGS[4], "unknown-status", "418", ""]
                ]}
            else:
                data = {"sheets": [{"properties": {"title": "Animals"}}]}
        else:
            return r.abort()
        return r.fulfill(status=200, content_type="application/json", body=json.dumps(data),
                         headers=cors)

    page.route("**/*", route)
    page.goto("https://scanner.herdmate.ag/gateway.html")
    expect(page.locator("#operationName")).to_have_text("Test ranch")
    page.locator("#pastureInput").fill("Barn")
    page.locator("#pastureInput").press("Enter")
    page.locator("#targetInput").fill("1")
    for tag in TAGS:
        page.locator("#tagInput").fill(tag)
        page.locator("#tagInput").press("Enter")
    expect(page.locator("#headcountNum")).to_have_text("1")
    expect(page.locator("#headcountVerification")).to_have_text("Tags scanned: 5 · Checking: 0 · Review: 4")
    expect(page.locator("#completeBadge")).to_be_visible()
    expected = ["414 — tap for record", "No active animal", "Multiple active animals", "Unlinked UHF", "Animal status unverified"]
    for tag, message in zip(TAGS, expected):
        expect(page.locator("#tbody tr").filter(has_text=tag)).to_contain_text(message)
    banner = page.locator("#headcountBanner")
    assert banner.evaluate("(e)=>e.scrollWidth <= e.clientWidth + 1"), "headcount banner overflows"
    page.locator("#tbody tr").filter(has_text=TAGS[0]).click()
    expect(page.locator("#animalModalOverlay .modal-title")).to_have_text("414 — Active")
    page.locator("#animalModalOverlay .modal-close").click()
    page.locator("#tbody tr").filter(has_text=TAGS[1]).click()
    expect(page.locator("#animalModalOverlay .modal-title")).to_have_text("No active animal")
    expect(page.locator("#animalModalOverlay")).to_contain_text("Scan retained for review")
    page.locator("#animalModalOverlay .modal-close").click()
    expect(page.locator("#sheetsBar")).to_contain_text("All data synced")
    assert sorted(row[3] for row in writes) == sorted(TAGS), "all raw observations must still reach the log"
    with page.expect_download() as download:
        page.evaluate("exportCSV()")
    csv = Path(download.value.path()).read_text()
    assert all(tag in csv for tag in TAGS)
    changed = True
    page.reload()
    expect(page.locator("#headcountVerification")).to_have_text("Tags scanned: 5 · Checking: 0 · Review: 5")
    expect(page.locator("#headcountNum")).to_have_text("0")
    expect(page.locator("#completeBadge")).to_be_hidden()
    expect(page.locator("#tbody tr").filter(has_text=TAGS[0])).to_contain_text("No active animal")
    assert len(writes) == 5, "roster recheck must not append scan history"
    assert not errors, errors
    print(json.dumps({"viewport": [width, height], "raw_observations": len(writes), "verified_before_reload": 1,
                      "verified_after_roster_change": 0, "page_errors": errors}))
    context.close()


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("DCC_TEST_CHROMIUM"),
                                    headless=True, args=["--no-sandbox"])
        for width, height in [(320, 480), (360, 640)]:
            scenario(browser, width, height)
        browser.close()
