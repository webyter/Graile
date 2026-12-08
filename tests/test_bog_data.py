import asyncio
import json

from server import bog_data, tools
from server.agent import stream_agent
from server.engine import GenParams

NOV = bog_data.BANK_ORIGIN + "/wp-content/uploads/2026/11/Summary-of-Economic-and-Financial-Data-November-2026-1.pdf"
SEP = bog_data.BANK_ORIGIN + "/wp-content/uploads/2026/09/Summary-of-Economic-and-Financial-Data-September-2026.pdf"
REPORT_TEXT = """PUBLIC
17-Nov-2026 Summary of Macroeconomic and Financial Data
2. Real Sector Indicators
2025:12   2026:01   2026:03   2026:06   2026:09
Gross Domestic Product (Quarterly)
Nominal (billion GHC) 377.4 · · · 420.3 372.1 · · ·
Quarterly Year-on-Year Growth (Real)
Overall GDP (incl oil, %) 5.8 · · · −0.4 6.0 · · ·
Overall GDP (excl oil, %) 7.1 · · · 6.3 5.4 · · ·
Note 1: Overall GDP growth for 2025 = 6.0%.
"""


def test_bank_report_index_only_uses_matching_official_path():
    malicious = NOV.replace("www.bog.gov.gh", "www.bog.gov.gh.example.test")
    wrong_month = NOV.replace("November", "September")
    assert bog_data.newest_report(f"""
        <a href="{SEP}">September</a>
        <a href="{wrong_month}">wrong</a>
        <a href="{malicious}">host</a>
        <a href="{NOV}">November</a>
        <script>const hidden = '<a href="{NOV.replace('2026/11', '2027/11').replace('November-2026','November-2027')}">not a real link</a>';</script>
    """) == (NOV, "November", "2026")
    assert bog_data.newest_report(f'<a href="{NOV}?x=5">query</a>') is None
    assert bog_data.newest_report(f'<a href="{malicious}">off-site</a>') is None
    assert bog_data.newest_report(f'<a href="{NOV}">file</a><a href="{NOV.replace("-1.pdf", ".pdf")}">other file</a>') is None


def test_gdp_checks_quarter_column_and_real_overall_series():
    assert bog_data.growth_rows(REPORT_TEXT) == {"2025Q4": "5.8", "2026Q1": "-0.4", "2026Q2": "6.0"}
    for invalid in (
        REPORT_TEXT.replace("2026:06", "2026:05"),
        REPORT_TEXT.replace("2026:09", "2026:06"),
        REPORT_TEXT.replace("Growth (Real)", "Growth (Nominal)"),
        REPORT_TEXT.replace("(incl oil, %)", "(excl oil, %)"),
        REPORT_TEXT.replace("−0.4 6.0", "6.0"),
        REPORT_TEXT.replace("5.8 · · · −0.4", "5.8 9.9 −0.4"),
    ):
        assert bog_data.growth_rows(invalid) == {}


def test_gdp_route_refuses_missing_quarter_and_preserves_web_opt_out(monkeypatch):
    prompt = "How fast did Ghana's real GDP grow year over year in Q2 2026? Cite the official release."
    route = tools.route_tool(prompt, allow_web=True)
    assert route["name"] == "ghana_real_gdp"
    assert json.loads(route["arguments"]) == {"period": "2026Q2"}
    assert tools.route_tool(prompt, allow_web=False) is None
    assert tools.route_tool(prompt + " My account details are in my report.", allow_web=True) is None
    assert tools.route_tool(prompt.replace("year over year", "quarter on quarter"), allow_web=True) is None
    assert tools.route_tool(prompt.replace("Q2", "Q5"), allow_web=True) is None

    seen = []

    async def read(url, *, cap):
        seen.append((url, cap))
        return f'<a href="{NOV}">official</a>'

    async def pdf(url):
        assert url == NOV
        return b"%PDF-test"

    monkeypatch.setattr(tools, "_read", read)
    monkeypatch.setattr(bog_data, "_download_pdf", pdf)
    monkeypatch.setattr(bog_data, "_read_rows", lambda _: (4, bog_data.growth_rows(REPORT_TEXT)))

    class NoGuess:
        async def stream_chat(self, *args, **kwargs):
            raise AssertionError("A confirmed table value or missing period does not need a model.")
            yield

    async def check():
        async def chat(question):
            messages = [{"role": "user", "content": question}]
            return [e async for e in stream_agent(NoGuess(), messages, GenParams(), allow_web=True)]

        events = await chat(prompt)
        card, = next(data["sources"] for kind, data in events if kind == "web_sources")
        assert card["url"] == NOV + "#page=4"
        assert card["recognized_publisher"] == "Bank of Ghana"
        assert "Q2 2026: 6.0%" in card["snippet"]
        assert "6.0% year over year in Q2 2026. [W1]" in next(data["text"] for kind, data in events if kind == "delta")
        events = await chat(prompt.replace("Q2", "Q3"))
        assert [kind for kind, _ in events] == ["tool_call", "tool_result", "delta", "done"]
        assert "couldn’t verify" in events[2][1]["text"]
        latest = await chat(prompt.replace("Q2 2026", "the latest published quarter"))
        assert "Q2 2026. [W1]" in next(data["text"] for kind, data in latest if kind == "delta")
        assert "disabled" in (await tools.execute_tool("ghana_real_gdp", {"period": "2026Q2"}))["error"]
        assert seen == [(bog_data.DATA_ARCHIVE, 400_000)] * 3
    asyncio.run(check())
