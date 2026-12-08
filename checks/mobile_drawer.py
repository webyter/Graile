"""Optional Playwright browser smoke: python checks/mobile_drawer.py (requires Playwright)."""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from tempfile import TemporaryDirectory
import json
import os

from playwright.sync_api import sync_playwright


root = Path(__file__).resolve().parents[1] / "web"
server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=root))
Thread(target=server.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{server.server_port}/"
fixtures = {
    "health": {"status": "ready", "model": "fixture", "capabilities": {"web": True}},
    "config": {"presets": [], "default_system": ""},
    "documents": {"documents": []},
}
try:
    with TemporaryDirectory(prefix="graile-mobile-") as profile, sync_playwright() as pw:
        executable = os.environ.get("BROWSER_BINARY")
        if os.environ.get("BROWSER_ENGINE") == "firefox":
            (Path(profile) / ".camoufox").mkdir()
            env = {"PATH": os.environ["PATH"], **dict.fromkeys((
                "HOME", "USERPROFILE", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_RUNTIME_DIR", "XDG_DATA_HOME",
            ), profile)}
            browser = pw.firefox.launch(
                headless=True,
                executable_path=executable,
                env=env,
                firefox_user_prefs={"media.peerconnection.enabled": False, "app.update.auto": False},
            )
        else:
            browser = pw.chromium.launch(executable_path=executable)
        for width in (320, 390, 1440):
            page = browser.new_page(viewport={"width": width, "height": 800})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.route("**/api/*", lambda route: route.fulfill(json=fixtures.get(route.request.url.split("/")[-1], {})))
            page.goto(url)
            assert page.evaluate("document.documentElement.scrollWidth === innerWidth"), width
            selector = "#sidebar"
            if width < 940:
                assert page.locator(selector).evaluate("(panel) => panel.inert"), width
                page.locator("#menu-btn").click()
                assert page.locator("#menu-btn").get_attribute("aria-expanded") == "true"
                assert page.evaluate("document.activeElement.id") == "new-chat"
                assert page.locator("#main").evaluate("(main) => main.inert")
                page.keyboard.press("Escape")
                assert page.evaluate("document.activeElement.id") == "menu-btn"
                page.locator("#menu-btn").click()
                page.locator("#new-chat").click()
                assert page.evaluate("document.activeElement.id") == "input"
                page.locator("#menu-btn").click()
                page.set_viewport_size({"width": 1440, "height": 800})
                page.wait_for_function("!document.querySelector('#main').inert && document.querySelector('#scrim').hidden")
            else:
                assert not page.locator(selector).evaluate("(panel) => panel.inert")
                page.locator("#rail-search").click()
                assert page.evaluate("document.activeElement.id") == "search"
                assert page.locator("#scrim").is_hidden()
            if width == 390:
                page.set_viewport_size({"width": width, "height": 800})
                download = {"count": 0, "state": None, "polls": 0}
                def mock_models(route):
                    if route.request.method == "POST":
                        download["count"] += 1
                        download["state"] = "error" if download["count"] == 1 else "downloading"
                        route.fulfill(status=202, json={"status": "downloading"})
                        return
                    if download["state"] == "downloading":
                        download["polls"] += 1
                        if download["polls"] > 1:
                            download["state"] = "installed"
                    state = download["state"]
                    route.fulfill(json={"models": [{
                        "id": "nomic-embed", "label": "Nomic fixture", "kind": "embed",
                        "quant": "Q8_0", "context": 2048, "size_mb": 140,
                        "installed": state == "installed", "current": False,
                        "progress": {"status": state, "percent": 40} if state else None,
                    }]})
                page.route("**/api/models", mock_models)
                page.route("**/api/models/*/download", mock_models)
                page.locator("#model-chip").click(timeout=3000)
                model = page.locator("#model-dialog")
                model.get_by_role("button", name="Download", exact=True).click(timeout=3000)
                model.get_by_role("button", name="Retry", exact=True).wait_for(timeout=3000)
                page.get_by_text("Model download failed. You can retry.", exact=True).wait_for(timeout=2500)
                model.get_by_role("button", name="Retry", exact=True).click(timeout=3000)
                model.get_by_role("button", name="Embeddings", exact=True).wait_for(timeout=5000)
                page.get_by_text("Model downloaded", exact=True).wait_for(timeout=2500)
                assert download["count"] == 2
                page.locator("#model-close").click()
                web_notice = page.locator("#web-notice")
                web_notice.get_by_text("Web on · Queries may be sent online", exact=True).wait_for(timeout=3000)
                page.locator("#tools-chip").click()
                assert web_notice.inner_text() == "Web off · Tools are off"
                page.locator("#tools-chip").click()
                web_notice.click()
                web_setting = page.locator("#web-default")
                web_setting.uncheck()
                page.locator("#modal-close").click()
                assert web_notice.inner_text() == "Web off · Local chat"
                web_notice.click()
                web_setting.check()
                page.locator("#modal-close").click()
                assert web_notice.inner_text() == "Web on · Queries may be sent online"
                cited_reply = ("See the documentation published in 2027 [W1, W2]. "
                               "The follow-up shipped on June 16, 2026 [W1]. "
                               "The report shipped on June 15, 2026 [W1]. "
                               "The old inflation rate was 5.4% [W1]. "
                               "The new inflation rate was 5.5% [W1].")
                def mock_chat(route):
                    body = route.request.post_data_json
                    assert body["tools"] and body["web"]
                    events = [
                        ("web_sources", {"provider": "Fixture web", "sources": [
                            {"label": "W1", "title": "Official Python docs", "url": "https://docs.python.org/3/",
                             "publisher_host": "misleading.example",
                             "snippet": "The report was released on 15 June 2026. Inflation was 5.40 per cent."},
                            {"label": "W2", "title": "Blocked link", "url": "javascript:alert(1)"},
                        ]}),
                        ("delta", {"text": cited_reply}),
                        ("done", {"completion_tokens": 5, "finish_reason": "length"}),
                    ]
                    route.fulfill(content_type="text/event-stream", body="".join(
                        f"event: {kind}\ndata: {json.dumps(payload)}\n\n" for kind, payload in events
                    ))
                page.route("**/api/chat", mock_chat)
                page.locator("#input").fill("Look up Python")
                page.locator("#input").press("Enter")
                link = page.get_by_role("link", name="[W1] Official Python docs")
                link.wait_for(timeout=3000)
                assert link.get_attribute("href") == "https://docs.python.org/3/"
                assert page.locator(".web-source-item .source-host").all_text_contents() == ["docs.python.org"]
                assert page.get_by_role("link", name="[W2] Blocked link").count() == 0
                inline = page.locator(".prose .source-citation")
                inline.first.wait_for(timeout=3000)
                assert inline.count() == 6
                assert inline.nth(0).get_attribute("href") == "https://docs.python.org/3/"
                assert inline.nth(1).get_attribute("title") == "No source was returned for this reference"
                warning = page.locator(".citation-note")
                warning.get_by_text("2027 does not appear in the cited excerpts (W1).", exact=False).wait_for(timeout=3000)
                assert "June 16, 2026 does not appear in the cited excerpts (W1)." in warning.inner_text()
                assert "June 15, 2026 does not appear" not in warning.inner_text()
                assert "5.5% does not appear in the cited excerpts (W1)." in warning.inner_text()
                assert "5.4% does not appear" not in warning.inner_text()

                page.get_by_text("See the documentation", exact=False).wait_for(timeout=3000)
                limit = page.locator(".limit-note")
                limit.get_by_text("This reply reached its length limit.", exact=False).wait_for(timeout=3000)
                assert page.get_by_text("Reached the reply limit", exact=True).is_visible()
                page.reload()
                limit.wait_for(timeout=3000)
                assert page.get_by_text("See the documentation", exact=False).is_visible()

                page.get_by_role("button", name="Chat actions").click()
                with page.expect_download(timeout=5000) as exported:
                    page.get_by_role("menuitem", name="Export as Markdown").click()
                exported_text = Path(exported.value.path()).read_text()
                assert cited_reply in exported_text
                assert "**Reply status:** Reached the reply length limit." in exported_text
                assert "- W1: [Official Python docs](<https://docs.python.org/3/>)" in exported_text
                assert "Blocked link" not in exported_text and "javascript:" not in exported_text
                assert "2027 does not appear in the cited excerpts (W1)." in exported_text
                assert "June 16, 2026 does not appear in the cited excerpts (W1)." in exported_text
                assert "June 15, 2026 does not appear" not in exported_text
                assert "5.5% does not appear in the cited excerpts (W1)." in exported_text
                assert "5.4% does not appear" not in exported_text

                page.unroute("**/api/chat", mock_chat)
                def mock_too_long(route):
                    route.fulfill(status=422, headers={"X-Graile-Error": "context-limit"},
                                  json={"detail": "Do not show the raw fallback response"})
                page.route("**/api/chat", mock_too_long)
                prompt = page.locator("#input")
                prompt.fill("An oversized request")
                prompt.press("Enter")
                alert = page.get_by_role("alert")
                alert.get_by_text("Shorten the prompt", exact=False).wait_for(timeout=3000)
                assert "raw fallback response" not in alert.inner_text()
                page.get_by_role("button", name="Chat actions").click()
                with page.expect_download(timeout=5000) as failed_export:
                    page.get_by_role("menuitem", name="Export as Markdown").click()
                failed_text = Path(failed_export.value.path()).read_text()
                assert "An oversized request" in failed_text
                assert "**Reply status:** Did not finish." in failed_text
                assert "raw fallback response" not in failed_text
                edit = alert.get_by_role("button", name="Edit prompt")
                prompt.fill("an unsent new draft")
                edit.click()
                assert prompt.input_value() == "an unsent new draft"
                prompt.fill("")
                edit.click()
                assert prompt.input_value() == "An oversized request"
                assert page.evaluate("document.activeElement.id") == "input"

                retries = page.get_by_role("button", name="Regenerate reply")
                assert retries.count() == 1, "Retry must not be exposed on older replies"
                assert page.locator(".msg.assistant").first.get_by_role("button", name="Copy reply").is_visible()
                page.unroute("**/api/chat", mock_too_long)
                captured = []
                def mock_retry(route):
                    captured.extend(route.request.post_data_json["messages"])
                    body = (
                        'event: delta\r\ndata: {\r\ndata: "text":"Retried successfully."}\r\n\r\n'
                        'event: done\r\ndata: {}\r\n\r\n'
                    )
                    route.fulfill(content_type="text/event-stream", body=body)
                page.route("**/api/chat", mock_retry)
                # Even an old reference or a programmatic click must not truncate history.
                page.locator('.msg.assistant [data-action="regenerate"]').first.evaluate("(button) => button.click()")
                assert not captured and alert.is_visible()
                retries.click()
                page.get_by_text("Retried successfully.", exact=True).wait_for(timeout=3000)
                assert page.get_by_text("See the documentation", exact=False).is_visible()

                assert [row["content"] for row in captured] == [
                    "Look up Python", cited_reply, "An oversized request"
                ]
                assert prompt.input_value() == "An oversized request"

                prompt.fill("Unsent text for Python chat")
                page.locator("#menu-btn").click()
                page.locator("#new-chat").click()
                assert prompt.input_value() == "", "An unsent draft must not follow you into a new chat"
                prompt.fill("Unsent text for new chat")
                page.locator("#menu-btn").click()
                page.locator(".conv-main").get_by_text("Look up Python", exact=True).click()
                assert prompt.input_value() == "Unsent text for Python chat"
                assert page.get_by_text("Retried successfully.", exact=True).is_visible()
                page.locator("#menu-btn").click()
                page.locator(".conv-main").get_by_text("New chat", exact=True).click()
                assert prompt.input_value() == "Unsent text for new chat"
                assert page.evaluate("document.activeElement.id") == "input"

                doc = {"id": "fixture-doc", "name": "notes.txt", "chunks": 1}
                page.route("**/api/documents", lambda route: route.fulfill(
                    status=201 if route.request.method == "POST" else 200,
                    json=doc if route.request.method == "POST" else {"documents": [doc]},
                ))
                page.locator("#file-input").set_input_files(
                    {"name": "notes.txt", "mimeType": "text/plain", "buffer": b"Sample document"}
                )
                attachment = page.locator("#doc-chips .doc-chip").get_by_text("notes.txt", exact=True)
                attachment.wait_for(timeout=3000)
                assert web_notice.inner_text() == "Web off · Document chat"
                local_requests = []
                def mock_doc_chat(route):
                    local_requests.append(route.request.post_data_json)
                    body = 'event: delta\ndata: {"text":"Local document reply."}\n\nevent: done\ndata: {}\n\n'
                    route.fulfill(content_type="text/event-stream", body=body)
                page.route("**/api/chat", mock_doc_chat)
                prompt.fill("Read the attached notes")
                prompt.press("Enter")
                page.get_by_text("Local document reply.", exact=True).wait_for(timeout=3000)
                assert local_requests[0]["web"] is False
                assert local_requests[0]["tools"] is True and local_requests[0]["documents"] == ["fixture-doc"]
                delete_responses = [503, 200]
                def mock_delete(route):
                    status = delete_responses.pop(0)
                    route.fulfill(status=status, json={"deleted": True} if status == 200 else {"detail": "unavailable"})
                page.route("**/api/documents/fixture-doc", mock_delete)
                page.locator("#menu-btn").click()
                page.locator("#settings-btn-2").click()
                delete = page.locator("#document-list").get_by_role("button", name="Delete document")
                delete.click(timeout=3000)
                page.get_by_role("status").get_by_text("Could not remove the document.", exact=False).wait_for(timeout=3000)
                assert delete.is_enabled() and attachment.count() == 1
                delete.click(timeout=3000)
                page.get_by_role("status").get_by_text("Document removed", exact=True).wait_for(timeout=3000)
                assert delete.count() == 0 and attachment.count() == 0 and not delete_responses
                page.locator("#modal-close").click()
                assert web_notice.inner_text() == "Web off · Document chat"
                page.locator("#menu-btn").click()
                page.locator("#new-chat").click()
                assert web_notice.inner_text() == "Web on · Queries may be sent online"

                page.evaluate("""() => {
                  let low = 0, high = 16 * 1024 * 1024;
                  while (low < high) {
                    const size = Math.ceil((low + high) / 2);
                    try {
                      localStorage.setItem("quota-fixture", "x".repeat(size));
                      low = size;
                    } catch (err) {
                      if (err.name !== "QuotaExceededError") throw err;
                      high = size - 1;
                    }
                  }
                  if (low === 16 * 1024 * 1024) throw new Error("Expected finite browser quota");
                }""")
                prompt.fill("Unsaved quota test")
                prompt.press("Enter")
                warning = page.locator("#storage-warning")
                warning.get_by_text("Browser storage could not save your chat changes.", exact=False).wait_for(timeout=3000)
                page.get_by_text("Local document reply.", exact=True).wait_for(timeout=3000)
                with page.expect_download(timeout=5000) as exported:
                    warning.get_by_role("button", name="Export this chat").click()
                assert "Unsaved quota test" in Path(exported.value.path()).read_text()
                page.evaluate('localStorage.removeItem("quota-fixture")')
                prompt.fill("Quota is available again")
                prompt.press("Enter")
                warning.wait_for(state="hidden", timeout=3000)
                page.wait_for_function("""() => JSON.parse(localStorage.getItem("graile.conversations.v1"))
                    .some((chat) => chat.messages.some((m) => m.content === "Unsaved quota test"))""")

                assert page.evaluate("document.documentElement.scrollWidth === innerWidth")

            if width in (320, 1440):
                # Old builds had no tool-default migration marker.
                storage_key = "ember.settings.v1" if width == 320 else "graile.settings.v1"
                legacy = {"tools": width == 1440, "web": False}
                page.evaluate("""([key, settings]) => {
                  localStorage.removeItem("graile.settings.v1");
                  localStorage.setItem(key, JSON.stringify(settings));
                }""", [storage_key, legacy])
                page.reload()
                notice = page.locator("#web-notice")
                label = "Web off · Tools are off" if width == 320 else "Web off · Local chat"
                notice.get_by_text(label, exact=True).wait_for(timeout=3000)
                calls = []
                def check_legacy_chat(route):
                    calls.append(route.request.post_data_json)
                    route.fulfill(content_type="text/event-stream", body='event: delta\ndata: {"text":"Offline fixture reply."}\n\nevent: done\ndata: {}\n\n')
                page.route("**/api/chat", check_legacy_chat)
                page.locator("#input").fill("What is the latest Bank of England base rate?")
                page.locator("#input").press("Enter")
                page.get_by_text("Offline fixture reply.", exact=True).wait_for(timeout=3000)
                assert calls[0]["tools"] is legacy["tools"] and calls[0]["web"] is False
                page.reload()
                notice.get_by_text(label, exact=True).wait_for(timeout=3000)
            assert not errors, errors
            print(f"{width}px viewport passed")
            page.close()
        # Simulate a browser that blocks all storage access, not just writes.
        page = browser.new_page(viewport={"width": 390, "height": 800})
        blocked_html = (root / "index.html").read_text().replace("<head>", """<head>
          <script>Object.defineProperty(window, 'localStorage', {get() {
            throw new DOMException('Storage blocked', 'SecurityError');
          }});</script>""", 1)
        page.route(url, lambda route: route.fulfill(content_type="text/html", body=blocked_html))
        errors = []
        calls = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        def mock_blocked_storage(route):
            name = route.request.url.split("/")[-1]
            if name == "chat":
                calls.append(route.request.post_data_json)
                route.fulfill(content_type="text/event-stream", body='event: delta\ndata: {"text":"Temporary chat reply."}\n\nevent: done\ndata: {}\n\n')
            else:
                route.fulfill(json=fixtures.get(name, {}))
        page.route("**/api/*", mock_blocked_storage)
        page.goto(url)
        warning = page.locator("#storage-warning")
        warning.wait_for(timeout=3000)
        page.locator("#web-notice").get_by_text("Web off · Local chat", exact=True).wait_for(timeout=3000)
        # Verify the theme remains usable and the change does not require storage.
        original_theme = page.locator("html").get_attribute("data-theme")
        theme_btn = page.locator("#theme-btn")
        theme_btn.evaluate("(button) => button.click()")
        assert page.locator("html").get_attribute("data-theme") in {"light", "dark"} - {original_theme}
        page.locator("#input").fill("What is the latest Bank of England base rate?")
        page.locator("#input").press("Enter")
        page.get_by_text("Temporary chat reply.", exact=True).wait_for(timeout=3000)
        assert calls[0]["tools"] is True and calls[0]["web"] is False
        with page.expect_download(timeout=5000) as exported:
            warning.get_by_role("button", name="Export this chat").click()
        assert "Temporary chat reply." in Path(exported.value.path()).read_text()
        page.reload()
        warning.wait_for(timeout=3000)
        assert not page.get_by_text("Temporary chat reply.", exact=True).count()
        assert not errors, errors
        page.close()
        print("Blocked storage, local-only chat, theme and export passed")
        # Crossing the former 60-chat boundary must not silently delete history.
        page = browser.new_page(viewport={"width": 390, "height": 800})
        errors = []
        calls = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.route("**/api/*", mock_blocked_storage)
        page.goto(url)
        page.evaluate("""() => {
          const chats = Array.from({length: 60}, (_, i) => ({
            id: 'history-' + i, title: i === 0 ? 'First saved chat' : 'Saved chat ' + i,
            createdAt: 1000 + i, updatedAt: 1000 + i, documents: [],
            messages: [{role: 'user', content: 'Saved message number ' + i}]
          }));
          localStorage.setItem('graile.conversations.v1', JSON.stringify(chats));
        }""")
        page.reload()
        page.get_by_text("Saved message number 59", exact=True).wait_for(timeout=3000)
        page.locator("#menu-btn").click()
        page.locator("#new-chat").click()
        page.locator("#input").fill("My sixty-first saved chat")
        page.locator("#input").press("Enter")
        page.get_by_text("Temporary chat reply.", exact=True).wait_for(timeout=3000)
        page.wait_for_function("""() => {
          const chats = JSON.parse(localStorage.getItem('graile.conversations.v1'));
          return chats.some(c => c.messages.some(m => m.content === 'Temporary chat reply.'));
        }""", timeout=3000)
        ids = page.evaluate("""() => JSON.parse(localStorage.getItem('graile.conversations.v1')).map(c => c.id)""")
        assert len(ids) == 61 and set(f"history-{i}" for i in range(60)) <= set(ids), ids
        page.reload()
        page.locator(".msg.user").get_by_text("My sixty-first saved chat", exact=True).wait_for(timeout=3000)
        page.locator("#menu-btn").click()
        page.locator("#search").fill("First saved chat")
        page.get_by_role("button", name="First saved chat", exact=True).click(timeout=3000)
        page.get_by_text("Saved message number 0", exact=True).wait_for(timeout=3000)
        assert not errors, errors
        page.close()
        print("All 61 chats retained; oldest searchable after reload")
        # Tabs share saved history; an old snapshot must not replace newer edits.
        context = browser.new_context(viewport={"width": 1440, "height": 800})
        context.route("**/api/*", mock_blocked_storage)
        first = context.new_page()
        stale = context.new_page()
        first.goto(url)
        first.evaluate("""localStorage.setItem('graile.conversations.v1', JSON.stringify([
          {id: 'kept', title: 'Keep', createdAt: 1000, updatedAt: 1001, system: '',
           documents: [], messages: [{role: 'user', content: 'Keep this'}]},
          {id: 'deleted', title: 'Delete me', createdAt: 1000, updatedAt: 1000, system: '',
           documents: [], messages: [{role: 'user', content: 'Delete this'}]}
        ]))""")
        first.reload()
        stale.goto(url)
        for tab in (first, stale):
            tab.locator(".msg.user").get_by_text("Keep this", exact=True).wait_for(timeout=3000)
        first.locator('.conv[data-id="deleted"] [data-action="delete"]').click(force=True)
        first.locator("#input").fill("Newer tab message")
        first.locator("#input").press("Enter")
        first.get_by_text("Temporary chat reply.", exact=True).wait_for(timeout=3000)
        first.wait_for_function("""() => {
          const chats = JSON.parse(localStorage.getItem('graile.conversations.v1'));
          return chats.length === 1 && chats[0].messages.some(m => m.content === 'Newer tab message');
        }""", timeout=3000)
        # Saving from the stale tab must neither erase the new reply nor restore the deletion.
        raw = first.evaluate("localStorage.getItem('graile.conversations.v1')")
        stale.locator("#input").fill("Unsaved older-tab message")
        stale.locator("#input").press("Enter")
        stale.get_by_text("Temporary chat reply.", exact=True).wait_for(timeout=3000)
        stale.locator(".msg.assistant [data-action='regenerate']").wait_for(timeout=3000)
        assert first.evaluate("localStorage.getItem('graile.conversations.v1')") == raw, "Stale tab overwrote saved chat history"
        conflict = stale.locator("#storage-warning")
        conflict.get_by_text("Another tab changed your saved chats.", exact=False).wait_for(timeout=3000)
        with stale.expect_download(timeout=5000) as exported:
            conflict.get_by_role("button", name="Export this chat").click()
        assert "Unsaved older-tab message" in Path(exported.value.path()).read_text()
        stale.reload()
        stale.locator(".msg.user").get_by_text("Newer tab message", exact=True).wait_for(timeout=3000)
        assert not stale.locator('.conv[data-id="deleted"]').count()
        context.close()
        print("Newer tab edits and deletions retained; older tab can export")
        # A document deleted elsewhere must not become an invisible attachment.
        page = browser.new_page(viewport={"width": 390, "height": 800})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.route("**/api/*", lambda route: route.fulfill(json=fixtures.get(route.request.url.split("/")[-1], {})))
        requests = []
        def mock_recovered_chat(route):
            requests.append(route.request.post_data_json)
            route.fulfill(content_type="text/event-stream", body='event: delta\ndata: {"text":"Recovered chat reply."}\n\nevent: done\ndata: {}\n\n')
        page.route("**/api/chat", mock_recovered_chat)
        page.goto(url)
        def seed_missing_attachment(was_used):
            page.evaluate("""used => localStorage.setItem('graile.conversations.v1', JSON.stringify([{
              id: 'stale-doc', title: 'Missing document chat', updatedAt: Date.now(),
              messages: [{role: 'user', content: 'A recovered chat'}],
              documents: ['missing-attachment'], usedDocuments: used
            }]))""", was_used)
            page.reload()
        for was_used in (False, True):
            seed_missing_attachment(was_used)
            notice = page.locator("#web-notice")
            notice.get_by_text("Web off · Document chat", exact=True).wait_for(timeout=3000)
            chip = page.locator("#doc-chips .doc-chip")
            chip.get_by_text("Unavailable attachment", exact=True).wait_for(timeout=3000)
            chip.get_by_role("button", name="Remove attachment").click()
            assert chip.count() == 0
            label = "Web off · Document chat" if was_used else "Web on · Queries may be sent online"
            notice.get_by_text(label, exact=True).wait_for(timeout=3000)
            page.wait_for_function("""() => JSON.parse(localStorage.getItem('graile.conversations.v1'))[0]
                .documents.length === 0""", timeout=3000)
            page.reload()
            notice.get_by_text(label, exact=True).wait_for(timeout=3000)
            page.locator("#input").fill("Can you answer from this chat?")
            page.locator("#input").press("Enter")
            page.get_by_text("Recovered chat reply.", exact=True).wait_for(timeout=3000)
            assert requests[-1]["documents"] == [] and requests[-1]["web"] is (not was_used)
        assert not errors, errors
        page.close()
        print("Missing attachment removable; previously used documents keep chats offline")
        # A nearly full chat must reject overflow before uploading the files.
        page = browser.new_page(viewport={"width": 390, "height": 800})
        page.route("**/api/*", lambda route: route.fulfill(json=fixtures.get(route.request.url.split("/")[-1], {})))
        uploads = []
        held_uploads = []
        hold_upload = False
        requests.clear()
        def mock_attachment_upload(route):
            if hold_upload:
                held_uploads.append(route)
                return
            uploads.append(route.request.post_data)
            route.fulfill(json={"id": f"new-{len(uploads)}", "name": f"File {len(uploads)}", "chunks": 1})
        page.route("**/api/documents", lambda route: mock_attachment_upload(route)
                   if route.request.method == "POST" else route.fulfill(json={"documents": []}))
        page.route("**/api/chat", mock_recovered_chat)
        page.goto(url)
        def seed_attachment_count(count):
            page.evaluate("""count => localStorage.setItem('graile.conversations.v1', JSON.stringify([{
              id: 'full-chat', title: 'Full chat', updatedAt: Date.now(),
              messages: [{role: 'user', content: 'My documents'}], usedDocuments: true,
              documents: Array.from({length: count}, (_, i) => 'fixture-' + i)
            }]))""", count)
            page.reload()
            page.locator("#web-notice").get_by_text("Web off · Document chat", exact=True).wait_for(timeout=3000)
        seed_attachment_count(19)
        file_input = page.locator('input[type="file"]')
        file_input.set_input_files([
            {"name": f"file-{i}.txt", "mimeType": "text/plain", "buffer": b"Sample"}
            for i in range(3)
        ])
        page.wait_for_function("""() => document.querySelector('input[type=file]').value === ''""", timeout=3000)
        assert len(uploads) == 1, f"Expected one upload; got {len(uploads)}"
        assert page.locator("#doc-chips .doc-chip").count() == 20
        page.get_by_role("status").get_by_text("2 files not attached", exact=False).wait_for(timeout=3000)
        page.locator("#input").fill("Check the full chat")
        page.locator("#input").press("Enter")
        page.get_by_text("Recovered chat reply.", exact=True).wait_for(timeout=3000)
        assert len(requests[-1]["documents"]) == 20 and requests[-1]["web"] is False
        # Recover chats saved by previous versions without deleting files or drafts.
        seed_attachment_count(21)
        page.locator("#input").fill("Keep this draft")
        page.locator("#input").press("Enter")
        assert len(requests) == 1
        assert page.locator("#input").input_value() == "Keep this draft"
        page.locator("#composer-hint").get_by_text("Remove 1 attachment", exact=False).wait_for(timeout=3000)
        page.locator("#doc-chips [data-doc-remove]").first.click()
        page.locator("#input").press("Enter")
        page.get_by_text("Recovered chat reply.", exact=True).wait_for(timeout=3000)
        assert len(requests) == 2 and len(requests[-1]["documents"]) == 20 and requests[-1]["web"] is False
        # Before an upload finishes, Enter must not send a document prompt as Web chat.
        page.evaluate("localStorage.removeItem('graile.conversations.v1')")
        page.reload()
        page.locator("#web-notice").get_by_text("Web on · Queries may be sent online", exact=True).wait_for(timeout=3000)
        hold_upload = True
        file_input.set_input_files({"name": "private.txt", "mimeType": "text/plain", "buffer": b"Local sample"})
        page.locator("#composer-hint").get_by_text("Finishing document uploads", exact=False).wait_for(timeout=3000)
        page.locator("#input").fill("Summarize the attached file")
        page.locator("#input").press("Enter")
        assert len(requests) == 2 and len(uploads) == 1, (requests, len(uploads), page.locator("#composer-hint").inner_text())
        assert page.locator("#input").input_value() == "Summarize the attached file"
        assert len(held_uploads) == 1
        hold_upload = False
        mock_attachment_upload(held_uploads.pop())
        page.locator("#web-notice").get_by_text("Web off · Document chat", exact=True).wait_for(timeout=3000)
        page.locator("#input").press("Enter")
        page.get_by_text("Recovered chat reply.", exact=True).wait_for(timeout=3000)
        assert requests[-1]["documents"] == ["new-2"] and requests[-1]["web"] is False
        page.close()
        print("Attachment limit, overflow recovery and offline sends after upload passed")
        # Long chats must remain complete locally while sending a bounded recent window.
        page = browser.new_page(viewport={"width": 390, "height": 800}, accept_downloads=True)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.route("**/api/*", lambda route: route.fulfill(json=fixtures.get(route.request.url.split("/")[-1], {})))
        long_requests = []
        request_limit = 200
        def mock_long_chat(route):
            request = route.request.post_data_json
            long_requests.append(request)
            if len(request["messages"]) > request_limit:
                route.fulfill(status=422, json={"detail": [{
                    "type": "too_long", "loc": ["body", "messages"],
                    "msg": f"List should have at most {request_limit} items"}]})
            else:
                route.fulfill(content_type="text/event-stream", body=(
                    'event: delta\ndata: {"text":"Long chat still works."}\n\nevent: done\ndata: {}\n\n'
                ))
        page.route("**/api/chat", mock_long_chat)
        page.route("**/api/config", lambda route: route.fulfill(json={
            "default_system": "", "presets": [], "max_chat_messages": request_limit
        }))
        page.goto(url)
        page.evaluate("""() => localStorage.setItem('graile.conversations.v1', JSON.stringify([{
          id: 'long-history', title: 'Long history', updatedAt: Date.now(), usedDocuments: true,
          documents: [], messages: Array.from({length: 200}, (_, i) => ({
            id: 'history-' + i, role: (i % 2 === 0 ? 'user' : 'assistant'), content: 'History entry ' + i
          }))
        }]))""")
        page.reload()
        page.get_by_text("History entry 0", exact=True).wait_for(timeout=3000)
        page.locator("#input").fill("Follow up after 200 messages")
        page.locator("#send-btn").click(timeout=3000)
        page.wait_for_function("document.querySelectorAll('.msg.assistant').length === 101", timeout=3000)
        assert len(long_requests) == 1 and len(long_requests[0]["messages"]) == 199, [len(r["messages"]) for r in long_requests]
        page.get_by_text("Long chat still works.", exact=True).wait_for(timeout=3000)
        assert long_requests[0]["messages"][0] == {"role": "user", "content": "History entry 2"}
        assert long_requests[0]["messages"][-1] == {"role": "user", "content": "Follow up after 200 messages"}
        assert long_requests[0]["web"] is False
        page.locator("#context-notice").get_by_text("Older messages stay saved", exact=False).wait_for(timeout=3000)
        page.locator("#more-btn").click()
        with page.expect_download(timeout=5000) as downloaded:
            page.locator('[data-menu="export"]').click()
        exported = Path(downloaded.value.path()).read_text()
        assert all(line in exported for line in ("History entry 0", "Follow up after 200 messages", "Long chat still works."))
        page.wait_for_function("""() => JSON.parse(localStorage.getItem('graile.conversations.v1'))[0]
            .messages.length === 202""", timeout=3000)
        request_limit = 6
        page.reload()
        page.get_by_text("History entry 0", exact=True).wait_for(timeout=3000)
        page.locator("#input").fill("Use the smaller configured window")
        page.locator("#send-btn").click(timeout=3000)
        page.wait_for_function("document.querySelectorAll('.msg.assistant').length === 102", timeout=3000)
        assert len(long_requests) == 2 and len(long_requests[1]["messages"]) == 5
        assert long_requests[1]["messages"][0] == {"role": "user", "content": "History entry 198"}
        assert long_requests[1]["messages"][-1]["content"] == "Use the smaller configured window"
        assert not errors, errors
        page.close()
        print("Long chats send only recent context; full saved history and exports are intact")
        # Closing a tab mid-reply must preserve the prompt and a clear retry path.
        context = browser.new_context(viewport={"width": 390, "height": 800})
        context.route("**/api/*", lambda route: route.fulfill(json=fixtures.get(route.request.url.split("/")[-1], {})))
        pending_chats = []
        page = context.new_page()
        held_requests = []
        page.route("**/api/chat", lambda route: held_requests.append(route))
        page.goto(url)
        page.locator("#input").fill("Keep this prompt if I close the tab")
        page.locator("#send-btn").click(timeout=3000)
        page.wait_for_function("""() => JSON.parse(localStorage.getItem('graile.conversations.v1') || '[]')
            .some(chat => chat.messages.some(m => m.role === 'assistant'))""", timeout=3000)
        assert len(held_requests) == 1, "The first request should still be pending"
        page.close()

        def finish_reply(route):
            pending_chats.append(route.request.post_data_json)
            route.fulfill(content_type="text/event-stream", body=(
                'event: delta\ndata: {"text":"Recovered after reopening."}\n\nevent: done\ndata: {}\n\n'))
        context.route("**/api/chat", finish_reply)
        page = context.new_page()
        page.goto(url)
        page.locator(".msg.user").get_by_text("Keep this prompt if I close the tab", exact=True).wait_for(timeout=3000)
        assert not pending_chats, "Reopening must not auto-send"
        page.get_by_role("alert").get_by_text("The previous reply was interrupted", exact=False).wait_for(timeout=3000)
        page.get_by_role("button", name="Regenerate reply").click(timeout=3000)
        page.get_by_text("Recovered after reopening.", exact=True).wait_for(timeout=3000)
        assert len(pending_chats) == 1
        assert pending_chats[-1]["messages"] == [{"role": "user", "content": "Keep this prompt if I close the tab"}]
        page.wait_for_function("""() => JSON.parse(localStorage.getItem('graile.conversations.v1'))[0]
            .messages.at(-1).content === 'Recovered after reopening.'""", timeout=3000)
        page.reload()
        page.get_by_text("Recovered after reopening.", exact=True).wait_for(timeout=3000)
        assert not page.get_by_role("alert").get_by_text("The previous reply was interrupted", exact=False).count()
        assert len(pending_chats) == 1
        context.close()
        print("Interrupted reply can be recovered after reopening without an automatic request")
        browser.close()
finally:
    server.shutdown()
    server.server_close()
