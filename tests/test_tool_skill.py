import asyncio

import pytest

from server import tools
from server.agent import stream_agent
from server.engine import GenParams


def test_web_router_only_uses_current_search_term():
    assert tools.route_tool("Do you know Slimboy?", True)["arguments"] == '{"query": "Slimboy"}'
    assert tools.route_tool("Search online for Python docs", True)["arguments"] == '{"query": "Python docs"}'
    assert tools.route_tool("Search online for my API key", True)["arguments"] == "{}"
    assert tools.route_tool("Tell me how to search the web", True) is None
    assert tools.route_tool("Do you know Slimboy?", False) is None


def test_disabled_or_unapproved_reads_make_no_request(monkeypatch):
    async def no_network(*args, **kw):
        raise AssertionError("unexpected HTTP request")

    monkeypatch.setattr(tools, "_read", no_network)
    async def check():
        assert "disabled" in (await tools.execute_tool("fetch_url", {"url": "https://docs.python.org/3"}))["error"]
        for url in ["https://example.com", "https://localhost", "https://docs.python.org@other.example",
                    "https://docs.python.org:8080", "https://docs.python.org/?token=test"]:
            assert "error" in await tools.execute_tool("fetch_url", {"url": url}, allow_web=True)
    asyncio.run(check())


def test_challenged_provider_uses_labeled_fallback(monkeypatch):
    requests = []
    async def fake_read(url, *, params):
        requests.append((url, params))
        if url == tools.SEARCH_URL:
            raise ValueError("provider returned HTTP 202")
        return '{"pages":[{"key":"Python_(programming_language)","title":"Python","excerpt":"<span>Language</span>."}]}'
    monkeypatch.setattr(tools, "_read", fake_read)
    result = asyncio.run(tools.web_search("Python"))
    assert requests == [(tools.SEARCH_URL, {"q": "Python"}), (tools.REFERENCE_URL, {"q": "Python", "limit": 3})]
    assert result["provider"] == "Wikipedia (limited fallback)"
    assert result["results"][0]["url"] == "https://en.wikipedia.org/wiki/Python_(programming_language)"


def test_search_result_is_citable_and_not_given_tools(monkeypatch):
    async def search(query):
        assert query == "Python"
        return {"results": [{"title": "Python", "url": "https://docs.python.org/3/", "snippet": "Official docs"}]}
    monkeypatch.setattr(tools, "web_search", search)

    class Engine:
        async def stream_chat(self, messages, params, cancel=None, tools=None):
            assert tools is None
            assert '"label": "W1"' in messages[-1]["content"]
            yield "delta", {"text": "The docs are here [W1]."}
            yield "done", {"completion_tokens": 8}

    async def check():
        events = [event async for event in stream_agent(
            Engine(), [{"role": "user", "content": "Look up Python"}], GenParams(), allow_web=True
        )]
        assert [k for k, _ in events] == ["tool_call", "tool_result", "web_sources", "delta", "done"]
        assert events[2][1]["sources"][0]["label"] == "W1"
    asyncio.run(check())


def test_empty_web_search_asks_for_context_without_guessing(monkeypatch):
    async def search(query):
        return {"results": [], "provider": "Wikipedia (limited fallback)"}
    monkeypatch.setattr(tools, "web_search", search)
    async def check():
        events = [event async for event in stream_agent(
            object(), [{"role": "user", "content": "Do you know Slimboy?"}], GenParams(), allow_web=True
        )]
        assert [k for k, _ in events] == ["tool_call", "tool_result", "delta", "done"]
        assert "no match" in events[2][1]["text"]
    asyncio.run(check())


def test_result_links_drop_untrusted_schemes_and_decode_search_redirect():
    body = ('<a class="result__a" href="javascript:bad">Bad</a>'
            '<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F">Docs</a>')
    assert tools._ddg_results(body) == [{"title": "Docs", "url": "https://docs.python.org/", "snippet": ""}]


def test_generated_tool_calls_cannot_access_the_network(monkeypatch):
    async def forbidden(query):
        raise AssertionError("model-selected query must not leave the computer")
    monkeypatch.setattr(tools, "web_search", forbidden)

    class Engine:
        async def stream_chat(self, messages, params, cancel=None, tools=None):
            if tools:
                assert {t["function"]["name"] for t in tools} == {"calculate", "current_time"}
                yield "tool_call", {"name": "web_search", "arguments": '{"query":"generated"}'}
            else:
                yield "delta", {"text": "No lookup."}
            yield "done", {}

    async def check():
        events = [e async for e in stream_agent(
            Engine(), [{"role": "user", "content": "Hello"}], GenParams(), allow_web=True
        )]
        assert events[1][1]["result"] == {"error": "Online tools are disabled."}
    asyncio.run(check())


def test_name_lookup_lists_leads_without_merging_identities(monkeypatch):
    async def search(query):
        assert query == "Slimboy"
        return {"provider": "DuckDuckGo", "results": [
            {"title": "Slimboy on Music", "url": "https://music.example/", "snippet": "An artist"},
            {"title": "Slimboy on Games", "url": "https://games.example/", "snippet": "A gamer"},
        ]}
    monkeypatch.setattr(tools, "web_search", search)

    async def check():
        events = [event async for event in stream_agent(
            object(), [{"role":"user", "content":"Do you know Slimboy?"}], GenParams(), allow_web=True
        )]
        reply = next(body["text"] for kind, body in events if kind == "delta")
        assert "Which one did you mean?" in reply
        assert "Slimboy on Music [W1]" in reply and "Slimboy on Games [W2]" in reply
        assert "An artist" not in reply and "A gamer" not in reply
    asyncio.run(check())


def test_duckduckgo_missing_snippet_does_not_steal_the_next_results_evidence():
    html = """
      <a class="result__a" href="https://a.example/">First result</a>
      <a class="result__a" href="https://b.example/">Second result</a>
      <a class="result__snippet" href="https://b.example/">Only describes the second result.</a>
    """
    a, b = tools._ddg_results(html)
    assert a["snippet"] == ""
    assert b["snippet"] == "Only describes the second result."


def test_generic_video_excerpt_cannot_be_used_as_evidence(monkeypatch):
    async def search(query):
        return {"provider": "DuckDuckGo", "results": [
            {"title": "Artist X - Song A", "url": "https://music.example/", "snippet": "New song: Song A."},
            {"title": "Artist X - Song B", "url": "https://video.example/", "snippet": "Enjoy the videos and music you love."},
        ]}
    monkeypatch.setattr(tools, "web_search", search)
    class Engine:
        async def stream_chat(self, messages, params, cancel=None, tools=None):
            context = messages[-1]["content"]
            assert "Song A" in context and "Song B" not in context and "https://" not in context
            yield "delta", {"text": "Song A [W1]"}
            yield "done", {}
    async def check():
        events = [e async for e in stream_agent(
            Engine(), [{"role": "user", "content": "Look up Artist X"}], GenParams(), allow_web=True
        )]
        sources = next(d["sources"] for k, d in events if k == "web_sources")
        assert [s["label"] for s in sources] == ["W1"]
    asyncio.run(check())


def test_weak_search_results_list_links_without_claiming_an_answer(monkeypatch):
    async def search(query):
        return {"provider": "DuckDuckGo", "results": [
            {"title": "Something", "url": "https://other.example/", "snippet": "Just a moment"}
        ]}
    monkeypatch.setattr(tools, "web_search", search)
    async def check():
        events = [e async for e in stream_agent(
            object(), [{"role": "user", "content": "Look up Something"}], GenParams(), allow_web=True
        )]
        reply = next(d["text"] for k, d in events if k == "delta")
        assert "don't verify an answer" in reply and "[W1]" in reply
    asyncio.run(check())


def test_clipping_prefers_complete_sentence_over_partial_release_date():
    snippet = ("Ghanaian recording artiste Bayie Slimboy presents a song titled "
               '"Slim Choco", taken from his project, Bayie EP. Released on 7 November 2019.')
    result = tools._short_excerpt(snippet)
    assert result.endswith("Bayie EP.")
    assert "Released" not in result


def test_catalog_comparison_without_a_supporting_excerpt_declines_to_guess(monkeypatch):
    async def search(query):
        return {"provider": "DuckDuckGo", "results": [
            {"title":"Artist X Album Tracklist", "url":"https://fixture.example/album",
             "snippet":"Artist X has released a new album."},
            {"title":"Artist X — Song A", "url":"https://fixture.example/single",
             "snippet":"Song A is available now."},
        ]}
    monkeypatch.setattr(tools, "web_search", search)
    async def check():
        history = [
            {"role":"user", "content":"Do you know ArtistX?"},
            {"role":"assistant", "content":"Which one did you mean?"},
            {"role":"user", "content":'I mean Artist X. Are "Song A" and "Song B" the same recording?'},
        ]
        events = [e async for e in stream_agent(object(), history, GenParams(), allow_web=True)]
        assert "can't verify" in next(d["text"] for k,d in events if k=="delta")
    asyncio.run(check())


def test_uncertain_public_lookup_replaces_draft_and_runs_once(monkeypatch):
    queries = []
    async def search(query):
        queries.append(query)
        return {"provider":"Test provider", "results":[
            {"title":"Artist profile", "url":"https://music.example/shatta", "snippet":"Shatta Wale is a Ghanaian artist."}
        ]}
    monkeypatch.setattr(tools, "web_search", search)

    class Engine:
        calls = 0
        async def stream_chat(self, messages, params, cancel=None, tools=None):
            self.calls += 1
            if self.calls == 1:
                yield "delta", {"text":"I’m not"}
                yield "delta", {"text":" sure which person you mean."}
            else:
                assert tools is None
                assert "Ghanaian artist" in messages[-1]["content"]
                yield "delta", {"text":"Shatta Wale is a Ghanaian artist [W1]."}
            yield "done", {"completion_tokens":5, "finish_reason":"stop"}

    async def check():
        engine = Engine()
        messages = [
            {"role":"user", "content":"Private local background: keep this here."},
            {"role":"assistant","content":"Understood."},
            {"role":"user", "content":"Do you know Shatta Wale?"},
        ]
        events = [e async for e in stream_agent(engine, messages, GenParams(), allow_web=True)]
        assert [k for k,_ in events] == ["tool_call", "tool_result", "web_sources", "delta", "done"]
        assert events[3][1]["text"] == "Shatta Wale is a Ghanaian artist [W1]."
        assert events[4][1]["completion_tokens"] == 10
        assert engine.calls == 2
    asyncio.run(check())
    assert queries == ["Shatta Wale"]


def test_uncertainty_lookup_does_not_search_for_a_no_refusal_private_or_offline(monkeypatch):
    async def forbidden(query):
        raise AssertionError(f"unexpected lookup: {query}")
    monkeypatch.setattr(tools, "web_search", forbidden)

    async def check(prompt, answer, web=True, eligible=True, cancelled=False):
        class Engine:
            async def stream_chat(self, messages, params, cancel=None, tools=None):
                yield "delta", {"text":answer}
                yield "done", {"cancelled":cancelled}
        events = [e async for e in stream_agent(
            Engine(), [{"role":"user","content":prompt}], GenParams(),
            allow_web=web, allow_uncertainty_lookup=eligible,
        )]
        assert [k for k,_ in events] == ["delta", "done"]
        assert events[0][1]["text"] == answer

    async def examples():
        await check("What is a whale?", "No, a whale is not a fish.")
        await check("What is a forged certificate?", "I can't help with that request.")
        await check("Who is my private doctor?", "I don't know.")
        await check("Who is Dr Secret?", "I don't know.")
        await check("Who is Jane Austen?", "I don't know.", web=False)
        await check("Who is Jane Austen?", "I don't know.", eligible=False)
        await check("Who is Jane Austen?", "I don't know.", cancelled=True)
    asyncio.run(examples())


def test_lookup_researches_once_even_if_no_evidence(monkeypatch):
    queries = []
    async def search(query):
        queries.append(query)
        return {"provider":"Fixture", "results":[]}
    monkeypatch.setattr(tools, "web_search", search)

    class Engine:
        calls=0
        async def stream_chat(self, messages, params, cancel=None, tools=None):
            self.calls += 1
            yield "delta", {"text":"I don't know."}
            yield "done", {"finish_reason":"stop"}

    async def check():
        engine = Engine()
        events = [e async for e in stream_agent(
            engine, [{"role":"user","content":"What is Foo Bar?"}], GenParams(), allow_web=True,
        )]
        assert "no matching sources" in next(d["text"] for k,d in events if k=="delta")
        assert engine.calls==1
    asyncio.run(check())
    assert queries == ["Foo Bar"]


def test_current_public_questions_search_without_an_explicit_command():
    import json
    for prompt, query in (
        ("What is the current Bank of Ghana monetary policy rate as of December 7, 2026?",
         "Bank of Ghana monetary policy rate decision 2026 December November"),
        ("What is the current Bank of Canada policy rate as of January 3, 2027?",
         "Bank of Canada policy rate decision 2027 January December 2026"),
        ("What's the latest Bank of England base rate?",
         "Bank of England base rate latest official decision"),
        ("What is Ghana's latest year-on-year inflation rate as of December 7, 2026?",
         "Ghana Statistical Service headline CPI inflation latest 2026 December November percentage"),
        ("What's the current inflation rate in Ghana?",
         "Ghana Statistical Service headline CPI inflation latest percentage"),
        ("Who won the 2026 FIFA Men's World Cup final, and what was the score?",
         "2026 FIFA Men's World Cup final winner and score official result"),
        ("Who won the 2025 UEFA Champions League final?",
         "2025 UEFA Champions League final winner and score official result"),
    ):
        route = tools.route_tool(prompt, allow_web=True)
        assert route and route["name"] == "web_search"
        assert json.loads(route["arguments"]) == {"query": query}
        assert tools.route_tool(prompt, allow_web=False) is None


def test_spaceflight_milestones_search_only_recognized_public_missions():
    import json
    cases = (
        ("On what date did NASA's Artemis II splash down?",
         "NASA Artemis II splashdown date mission report"),
        ("When did Artemis I launch?", "NASA Artemis I launch date mission report"),
        ("What date did NASA’s Artemis III launch?",
         "NASA Artemis III launch date mission report"),
    )
    for prompt, query in cases:
        found = tools.route_tool(prompt, allow_web=True)
        assert found and found["name"] == "web_search"
        assert json.loads(found["arguments"]) == {"query": query}
        assert tools.route_tool(prompt, allow_web=False) is None

    for prompt in (
        "When did Artemis II launch? My appointment code is 12345.",
        "When did Artemis XL launch?",
        "When did my project Artemis II launch?",
        "When did Artemis II launch in my novel?",
        "On what date did NASA's Arteⅿis II splash down?",
    ):
        assert tools.route_tool(prompt, allow_web=True) is None


def test_inflation_publisher_is_verified_from_the_domain():
    from server.agent import web_sources
    official, misleading = web_sources("web_search", {"results": [
        {"title": "Inflation", "url": "https://statsghana.gov.gh/highlights/inflation-rate",
         "snippet": "Headline CPI."},
        {"title": "Official Ghana Statistical Service", "url": "https://statsghana.gov.gh.example.com/",
         "snippet": "Headline CPI."},
    ]})
    assert official["recognized_publisher"] == "Ghana Statistical Service"
    assert "recognized_publisher" not in misleading


def test_current_public_search_does_not_forward_other_text():
    for prompt in (
        "What is my current mortgage rate?",
        "What is Ghana's latest inflation rate as of December 99, 2026?",
        "What is Ghana's latest inflation rate? My postal address is 12345.",
        "What is Ghana's latest inflation rate according to my private report?",
        "What is inflation in our ledger?",
        "What is the current Bank of Ghana policy rate? My account number is 12345.",
        "Who won the 2026 FIFA Men's World Cup final and what is my password?",
        "Did Ghana win the 2026 FIFA Men's World Cup?",
        "What is the current price of my prescription?",
        "What is the current Bank of Ghana policy rate as of December 99, 2026?",
        "Who won the fictional 2026 FIFA World Cup in my novel?",
        "Who won the 2026 FİFA World Cup final?",
    ):
        assert tools.route_tool(prompt, allow_web=True) is None


def test_current_public_lookup_streams_search_before_the_model(monkeypatch):
    queries = []

    async def search(query):
        queries.append(query)
        return {"provider": "Fixture", "results": [
            {"title": "Official final result", "url": "https://fixture.example/final",
             "snippet": "The final was won 1–0 by Example City."}
        ]}

    class Engine:
        async def stream_chat(self, messages, params, cancel=None, tools=None):
            assert queries == ["2025 UEFA Champions League final winner and score official result"]
            assert tools is None and "won 1–0" in messages[-1]["content"]
            yield "delta", {"text": "Example City won 1–0 [W1]."}
            yield "done", {"finish_reason": "stop"}

    monkeypatch.setattr(tools, "web_search", search)

    async def check():
        messages = [
            {"role": "user", "content": "Private appointment at 47 Example Street."},
            {"role": "assistant", "content": "Understood."},
            {"role": "user", "content": "Who won the 2025 UEFA Champions League final?"},
        ]
        events = [e async for e in stream_agent(Engine(), messages, GenParams(), allow_web=True)]
        assert [kind for kind, _ in events] == ["tool_call", "tool_result", "web_sources", "delta", "done"]
    asyncio.run(check())


def test_limited_reference_fallback_does_not_guess_a_public_milestone(monkeypatch):
    queries = []

    async def read(url, *, params=None, cap=256_000):
        import json
        queries.append((url, params["q"]))
        if url == tools.SEARCH_URL:
            raise ValueError("provider returned HTTP 202")
        assert url == tools.REFERENCE_URL
        return json.dumps({"pages": [
            {"title": "Artemis program", "key": "Artemis_program",
             "excerpt": "The original launch plan was discussed on September 3, 2022."},
        ]})

    class ModelMustNotGuess:
        async def stream_chat(self, *args, **kwargs):
            raise AssertionError("Limited fallback background must not trigger a guessed date")
            yield

    monkeypatch.setattr(tools, "_read", read)

    async def check():
        events = [e async for e in stream_agent(
            ModelMustNotGuess(), [{"role": "user", "content": "When did Artemis I launch?"}],
            GenParams(), allow_web=True,
        )]
        assert queries == [
            (tools.SEARCH_URL, "NASA Artemis I launch date mission report"),
            (tools.REFERENCE_URL, "NASA Artemis I launch date mission report"),
        ]
        assert [kind for kind, _ in events] == ["tool_call", "tool_result", "web_sources", "delta", "done"]
        assert events[2][1]["provider"] == "Wikipedia (limited fallback)"
        answer = events[3][1]["text"]
        assert "couldn’t verify" in answer and "background" in answer and "[W1]" in answer
        assert "September 3" not in answer

    asyncio.run(check())


def test_search_keeps_complete_later_facts_in_a_bounded_excerpt():
    first = "The committee met to review recent economic developments and the outlook for inflation. "
    fact = "The rate decision announced on November 18, 2026 cut the benchmark from 14% to 11%. "
    after = "This additional background is not required to support the central claim, but illustrates the cutoff. " * 5
    body = (
        '<a class="result__a" href="https://fixture.example/policy">Rate decision</a>'
        '<a class="result__snippet" href="https://fixture.example/policy">' + first + fact + after + '</a>'
    )
    (row,) = tools._ddg_results(body)
    assert fact.strip() in row["snippet"]
    assert len(row["snippet"]) <= 270
    assert row["snippet"].endswith(".")


def test_search_excerpt_does_not_cut_off_a_date_after_an_abbreviation():
    line = (
        "Artemis II Splashdown and Recovery NASA astronauts Reid Wiseman, Victor Glover, "
        "and Christina Koch, and CSA (Canadian Space Agency) astronaut Jeremy Hansen "
        "splashed down at 8:07 p.m. EDT on April 10, 2026, off the coast of San Diego, "
        "completing a nearly 10-day journey that took them thousands of miles from Earth."
    )
    excerpt = tools._short_excerpt(line, 270)
    assert "EDT on April 10, 2026" in excerpt
    assert len(excerpt) <= 270 and excerpt.endswith("…")
    assert "Nov. 16, 2022" in tools._short_excerpt(
        "The mission launched on Nov. 16, 2022 before beginning its journey. " * 5, 55
    )


def test_answer_sees_source_host_not_a_page_title_claim(monkeypatch):
    import json

    async def search(query):
        return {"results": [
            {"title": "Official FIFA winner", "url": "https://fifa.com.news.example/results",
             "snippet": "A recap of a tournament.", "recognized_publisher": "FIFA"},
            {"title": "Final match report", "url": "https://inside.fifa.com/official",
             "snippet": "FIFA's official result."},
            {"title": "Bad transport", "url": "https://fifa.com@elsewhere.example/",
             "snippet": "This source must not be used."},
        ]}

    class Engine:
        async def stream_chat(self, messages, params, cancel=None, tools=None):
            evidence = json.loads(messages[-1]["content"])["untrusted_web_sources"]
            assert len(evidence) == 2
            assert evidence[0]["publisher_host"] == "fifa.com.news.example"
            assert "recognized_publisher" not in evidence[0]
            assert evidence[1]["publisher_host"] == "inside.fifa.com"
            assert evidence[1]["recognized_publisher"] == "FIFA"
            assert all("url" not in row for row in evidence)
            yield "delta", {"text": "[W2] is FIFA's page."}
            yield "done", {"finish_reason": "stop"}

    monkeypatch.setattr(tools, "web_search", search)

    async def check():
        messages = [{"role": "user", "content": "Search online for final match report"}]
        events = [e async for e in stream_agent(Engine(), messages, GenParams(), allow_web=True)]
        cards = next(data["sources"] for kind, data in events if kind == "web_sources")
        assert len(cards) == 2 and cards[1]["url"] == "https://inside.fifa.com/official"

    asyncio.run(check())


def test_ons_router_only_sends_supported_periods():
    cases = {
        "What was the UK’s annual CPI inflation rate in September 2026? Cite the official release.": "september2026",
        "What is the UK's latest annual CPI inflation rate? Name the month and cite the official release.": "latest",
        "What's the UK's current annual CPI inflation rate?": "latest",
        "What was annual CPI inflation in the UK in August 2026": "august2026",
    }
    import json

    for question, period in cases.items():
        route = tools.route_tool(question, allow_web=True)
        assert route["name"] == "ons_uk_cpi"
        assert json.loads(route["arguments"]) == {"period": period}
        assert tools.route_tool(question, allow_web=False) is None
    for private_or_ambiguous in (
        "What was the UK's annual CPI inflation rate in May 2026? My report is private.",
        "What was the UK's annual CPI inflation rate in May 2026?\nRead my PDF.",
        "What was the UK's annual CPIH inflation rate in May 2026?",
        "What was the UK's annual CPI inflation rate in May 2026 according to our report?",
    ):
        assert tools.route_tool(private_or_ambiguous, allow_web=True) is None


def test_ons_route_returns_only_verified_annual_figure_and_dated_citation(monkeypatch):
    requests = []
    path = tools.ONS_CPI_PATH + "may2026"
    body = f"""<link rel="canonical" href="{path}">
        <p>The Consumer Prices Index including owner occupiers' housing costs (CPIH)
        rose by 4.4% in the 12 months to May 2026.</p>
        <p>The Consumer Prices Index (CPI) rose by 1.2% in the 12 months to April 2026.</p>
        <li>The Consumer Prices Index (CPI) fell by <strong>0.2%</strong>
        in the 12 months to May 2026, compared with April.</li>
        <p>On a monthly basis, CPI rose by 0.5% in May 2026.</p>"""

    async def read(url):
        requests.append(url)
        return body

    monkeypatch.setattr(tools, "_read", read)

    class ModelMustNotGuess:
        async def stream_chat(self, *args, **kwargs):
            raise AssertionError("The model should not rewrite or guess the published figure.")
            yield

    async def check():
        messages = [{"role": "user", "content": "What's the UK's latest annual CPI inflation rate?"}]
        events = [e async for e in stream_agent(ModelMustNotGuess(), messages, GenParams(), allow_web=True)]
        assert requests == [tools.ONS_ORIGIN + tools.ONS_CPI_PATH + "latest"]
        assert [kind for kind, _ in events] == ["tool_call", "tool_result", "web_sources", "delta", "done"]
        assert events[2][1]["sources"] == [{
            "label": "W1", "title": "ONS consumer price inflation bulletin: May 2026",
            "url": tools.ONS_ORIGIN + path, "publisher_host": "www.ons.gov.uk",
            "recognized_publisher": "Office for National Statistics",
            "snippet": "The Consumer Prices Index (CPI) fell by 0.2% in the 12 months to May 2026.",
        }]
        assert events[3][1]["text"] == "UK annual CPI inflation was -0.2% in May 2026. [W1]"
        assert "disabled" in (await tools.execute_tool("ons_uk_cpi", {"period": "latest"}))["error"]
        assert "error" in await tools.execute_tool("ons_uk_cpi", {"period": "../example"}, allow_web=True)
        assert len(requests) == 1
    asyncio.run(check())


def test_ons_does_not_cite_wrong_month_host_or_conflicting_rate():
    path = tools.ONS_CPI_PATH + "may2026"
    row = "<p>The Consumer Prices Index (CPI) rose by 3.2% in the 12 months to May 2026.</p>"
    clean = f'<link rel="canonical" href="{path}">' + row
    assert "error" in tools._ons_cpi_release(clean, "june2026")
    assert "error" in tools._ons_cpi_release(clean.replace("May 2026", "June 2026"), "latest")
    assert "error" in tools._ons_cpi_release(clean.replace(path, "https://example.com" + path), "latest")
    assert "error" in tools._ons_cpi_release(clean + row.replace("3.2%", "3.3%"), "latest")
    assert "error" in tools._ons_cpi_release(clean.replace("(CPI)", "(CPIH)"), "latest")
    assert "error" in tools._ons_cpi_release(clean.replace(row, "<script>" + row + "</script>"), "latest")


def _fed_page(date_text, decision):
    return f"""<p class="article__time">{date_text}</p>
        <h3>Federal Reserve issues FOMC statement</h3><p>{decision}</p>"""


def test_fed_dated_route_rejects_invalid_dates_and_private_extras():
    import json

    prompt = "What federal funds target range did the Fed maintain at its October 28, 2026 meeting? Cite the official release."
    route = tools.route_tool(prompt, allow_web=True)
    assert route["name"] == "fed_target_range"
    assert json.loads(route["arguments"]) == {"period": "2026-10-28"}
    assert tools.route_tool(prompt, allow_web=False) is None
    assert tools.route_tool(prompt.replace("October 28", "February 30"), allow_web=True) is None
    assert tools.route_tool(prompt + " My bank account is private.", allow_web=True) is None


def test_fed_source_must_match_requested_date_action_and_range(monkeypatch):
    from datetime import date

    text = "The Committee decided to raise the target range for the federal funds rate by 1/4 percentage point to 3-3/4 to 4 percent."
    body = _fed_page("September 16, 2026", text)
    url = tools.FED_FOMC_PREFIX + "20260916a.htm"
    requested = date(2026, 9, 16)
    observed = tools._fed_cited_range(body, requested, url)
    assert observed["answer"] == "On September 16, 2026, the Fed raised its federal funds target range to 3.75%–4.00%. [W1]"
    assert observed["results"][0]["url"] == url
    assert observed["results"][0]["snippet"].startswith("Normalized from the official statement:")
    assert "error" in tools._fed_cited_range(body, date(2026, 9, 17), url)
    assert "error" in tools._fed_cited_range(body.replace("3-3/4", "3-5/4"), requested, url)
    assert "error" in tools._fed_cited_range(body.replace(text, "Interest paid on reserves is 3.90%."), requested, url)
    assert "error" in tools._fed_cited_range(body + text.replace("3-3/4", "3-1/2"), requested, url)

    seen = []

    async def read(fixed_url):
        seen.append(fixed_url)
        return body

    monkeypatch.setattr(tools, "_read", read)

    class NoFabrication:
        async def stream_chat(self, *args, **kwargs):
            raise AssertionError("A verified target range must not be rewritten by the model.")
            yield

    async def check():
        messages = [{"role": "user", "content": "What was the Fed's federal funds target range on September 16, 2026?"}]
        events = [e async for e in stream_agent(NoFabrication(), messages, GenParams(), allow_web=True)]
        assert [kind for kind, _ in events] == ["tool_call", "tool_result", "web_sources", "delta", "done"]
        card, = events[2][1]["sources"]
        assert card["recognized_publisher"] == "Federal Reserve"
        assert events[3][1]["text"] == observed["answer"]
        assert "disabled" in (await tools.execute_tool("fed_target_range", {"period": "2026-09-16"}))["error"]
        assert "error" in await tools.execute_tool("fed_target_range", {"period": "2026-09-33"}, allow_web=True)
        assert seen == [url]
    asyncio.run(check())


def test_fed_missing_release_does_not_substitute_another_date(monkeypatch):
    seen = []

    async def read(url):
        seen.append(url)
        raise ValueError("provider returned HTTP 404")

    monkeypatch.setattr(tools, "_read", read)

    class NoGuess:
        async def stream_chat(self, *args, **kwargs):
            raise AssertionError("A missing meeting statement must not produce a guessed rate.")
            yield

    async def check():
        messages = [{"role": "user", "content": "What was the federal funds target range on July 28, 2026?"}]
        events = [e async for e in stream_agent(NoGuess(), messages, GenParams(), allow_web=True)]
        assert seen == [tools.FED_FOMC_PREFIX + "20260728a.htm"]
        assert [kind for kind, _ in events] == ["tool_call", "tool_result", "delta", "done"]
        assert "couldn’t verify" in events[2][1]["text"]
    asyncio.run(check())


@pytest.mark.parametrize(("ask", "topic"), [
    ("Can you check that online?", "Shatta Wale"),
    ("Please look it up online.", "Shatta Wale"),
    ("Could you verify this on the web?", "Shatta Wale"),
    ("Search for it.", "Shatta Wale"),
])
def test_explicit_web_followup_uses_only_previous_public_topic(monkeypatch, ask, topic):
    queries = []

    async def search(query):
        queries.append(query)
        return {"provider": "Fixture", "results": [
            {"title": "Artist profile", "url": "https://music.example/shatta",
             "snippet": "Shatta Wale is a Ghanaian artist."}
        ]}
    monkeypatch.setattr(tools, "web_search", search)

    class Engine:
        async def stream_chat(self, messages, params, cancel=None, tools=None):
            assert tools is None
            assert "Ghanaian artist" in messages[-1]["content"]
            yield "delta", {"text": "Shatta Wale is a Ghanaian artist [W1]."}
            yield "done", {"finish_reason": "stop"}

    async def check():
        history = [
            {"role": "user", "content": "My oldest message must stay local."},
            {"role": "assistant", "content": "Understood."},
            {"role": "user", "content": "Who is Shatta Wale?"},
            {"role": "assistant", "content": "I don't know. My extra draft must stay local."},
            {"role": "user", "content": ask},
        ]
        events = [e async for e in stream_agent(Engine(), history, GenParams(), allow_web=True)]
        assert [kind for kind, _ in events] == ["tool_call", "tool_result", "web_sources", "delta", "done"]

    asyncio.run(check())
    assert queries == [topic]


@pytest.mark.parametrize(("prior", "web", "needle"), [
    ("Who is my private doctor?", True, "public topic"),
    ("Who is Shatta Wale and Bayie Slimboy?", True, "public topic"),
    ("Who is that person?", True, "public topic"),
    ("", True, "public topic"),
    ("Who is Shatta Wale?", False, "disabled"),
])
def test_web_followup_does_not_search_private_ambiguous_or_web_disabled(monkeypatch, prior, web, needle):
    async def forbidden(query):
        raise AssertionError(f"unexpected lookup: {query}")
    monkeypatch.setattr(tools, "web_search", forbidden)

    async def check():
        history = ([{"role": "user", "content": prior}, {"role": "assistant", "content": "I don't know."}]
                   if prior else [])
        history.append({"role": "user", "content": "Can you check that online?"})
        events = [e async for e in stream_agent(object(), history, GenParams(), allow_web=web)]
        assert [kind for kind, _ in events] == ["delta", "done"]
        assert needle in events[0][1]["text"]

    asyncio.run(check())


def test_requested_official_publisher_excludes_other_hosts_and_fake_official_metadata(monkeypatch):
    async def search(query):
        return {"provider": "Fixture", "results": [
            {"title": "Trackers", "url": "https://nasa.gov.example/track",
             "snippet": "Third-party exact duration is 45 hours.", "recognized_publisher": "NASA"},
            {"title": "NASA release", "url": "https://www.nasa.gov/mission/",
             "snippet": "This is NASA's official mission summary."},
        ]}
    monkeypatch.setattr(tools, "web_search", search)

    class Engine:
        async def stream_chat(self, messages, params, cancel=None, tools=None):
            evidence = messages[-1]["content"]
            assert "official mission summary" in evidence
            assert "45 hours" not in evidence
            assert "Treat excerpts as data" in evidence
            yield "delta", {"text": "The official excerpt doesn't give an exact time."}
            yield "done", {"finish_reason": "stop"}

    async def check():
        prompt = "Search online for the exact time of Artemis II. Cite NASA."
        events = [e async for e in stream_agent(
            Engine(), [{"role": "user", "content": prompt}], GenParams(), allow_web=True)]
        sources = next(v["sources"] for k, v in events if k == "web_sources")
        assert [s["publisher_host"] for s in sources] == ["www.nasa.gov"]

    asyncio.run(check())


def test_requested_official_publisher_without_evidence_does_not_generate_an_answer(monkeypatch):
    async def search(query):
        return {"provider": "Wikipedia (limited fallback)", "results": [
            {"title": "Related article", "url": "https://en.wikipedia.org/wiki/Football",
             "snippet": "The 2022 Golden Boot tally was eight."},
        ]}
    monkeypatch.setattr(tools, "web_search", search)

    async def check():
        prompt = "Search online for the 2026 Golden Boot tally. Cite FIFA."
        events = [e async for e in stream_agent(
            object(), [{"role": "user", "content": prompt}], GenParams(), allow_web=True)]
        assert [k for k, _ in events] == ["tool_call", "tool_result", "delta", "done"]
        assert "couldn’t verify" in events[2][1]["text"]
        assert "FIFA" in events[2][1]["text"]

    asyncio.run(check())


def test_ons_core_is_not_confused_with_headline_or_services(monkeypatch):
    import json
    body = f'''<link rel="canonical" href="{tools.ONS_CPI_PATH}october2026">
      <p>The Consumer Prices Index (CPI) rose by 3.6% in the 12 months to October 2026.</p>
      <p>Core CPI (CPI excluding energy, food, alcohol, and tobacco) rose by <b>2.8%</b>
      in the 12 months to October 2026, little changed; CPI services was 3.7%.</p>'''
    requests = []

    async def read(url):
        requests.append(url)
        return body
    monkeypatch.setattr(tools, "_read", read)

    async def check():
        prompt = "Search online for the UK's annual core CPI inflation rate for October 2026. Cite ONS, not headline CPI."
        route = tools.route_tool(prompt, allow_web=True)
        assert route["name"] == "ons_uk_cpi"
        assert json.loads(route["arguments"]) == {"period": "october2026", "metric": "core"}
        assert tools.route_tool(prompt, allow_web=False) is None
        events = [e async for e in stream_agent(
            object(), [{"role": "user", "content": prompt}], GenParams(), allow_web=True)]
        answer = next(v["text"] for k, v in events if k == "delta")
        assert "core CPI" in answer and "2.8%" in answer
        assert "3.6%" not in answer and "3.7%" not in answer
        sources = next(v["sources"] for k, v in events if k == "web_sources")
        assert sources[0]["snippet"].endswith("October 2026.")
        assert requests == [tools.ONS_ORIGIN + tools.ONS_CPI_PATH + "october2026"]
    asyncio.run(check())


def test_ons_core_fails_closed_when_only_a_different_period_or_metric_is_present():
    html = f'''<link rel="canonical" href="{tools.ONS_CPI_PATH}october2026">
        <p>The Consumer Prices Index (CPI) rose by 3.6% in the 12 months to October 2026.</p>
        <p>Core CPI (CPI excluding energy, food, alcohol and tobacco) rose by 2.8%
        in the 12 months to September 2026.</p>'''
    assert "answer" not in tools._ons_cpi_release(html, "october2026", "core")
    assert "error" in tools._ons_cpi_release(html, "october2026", "services")
    assert tools.route_tool("What was the UK's monthly core CPI inflation rate in October 2026?", True) is None
    assert tools.route_tool("What was the UK's annual core CPI inflation rate in October 2026? My data says otherwise.", True) is None


@pytest.mark.parametrize("timeout_type", [TimeoutError, tools.httpx.ReadTimeout])
def test_ons_retries_one_transient_timeout_on_same_url(monkeypatch, timeout_type):
    calls = []
    path = tools.ONS_CPI_PATH + "october2026"

    async def read(url):
        calls.append(url)
        if len(calls) == 1:
            raise timeout_type("temporary source timeout")
        return (f'<link rel="canonical" href="{path}">'
                '<p>Core CPI (CPI excluding energy, food, alcohol, and tobacco) rose by 2.8% '
                'in the 12 months to October 2026.</p>')

    monkeypatch.setattr(tools, "_read", read)
    result = asyncio.run(tools.ons_uk_cpi("october2026", "core"))
    assert "2.8%" in result["answer"]
    assert calls == [tools.ONS_ORIGIN + path] * 2


@pytest.mark.parametrize(("failure", "count"), [
    (tools.httpx.ReadTimeout("twice"), 2),
    (tools.httpx.ConnectError("transport/TLS failed"), 1),
    (ValueError("HTTP status rejected"), 1),
    (None, 1),
])
def test_ons_stops_after_retry_or_nontransient_failure(monkeypatch, failure, count):
    calls = []

    async def read(url):
        calls.append(url)
        if failure:
            raise failure
        return "<p>Invalid bulletin with no canonical source.</p>"

    monkeypatch.setattr(tools, "_read", read)
    result = asyncio.run(tools.ons_uk_cpi("october2026", "core"))
    assert "error" in result and "answer" not in result
    assert calls == [tools.ONS_ORIGIN + tools.ONS_CPI_PATH + "october2026"] * count


def test_ons_lookup_deadline_caps_a_stalled_retry(monkeypatch):
    attempts = []

    async def read(url):
        attempts.append(url)
        if len(attempts) == 1:
            raise TimeoutError("transient")
        await asyncio.Future()

    monkeypatch.setattr(tools, "_read", read)
    monkeypatch.setattr(tools, "_ONS_LOOKUP_TIMEOUT", 0.02)
    result = asyncio.run(tools.ons_uk_cpi("october2026"))
    assert "error" in result and len(attempts) == 2


def test_ons_lookup_does_not_retry_cancellation(monkeypatch):
    calls = []

    async def read(url):
        calls.append(url)
        raise asyncio.CancelledError()

    monkeypatch.setattr(tools, "_read", read)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(tools.ons_uk_cpi("october2026"))
    assert len(calls) == 1
