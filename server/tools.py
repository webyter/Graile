"""Small, auditable tool set for the local agent loop."""

from __future__ import annotations

import asyncio
import ast
import html
import json
import operator
import re
from datetime import date, datetime, timedelta
from decimal import Decimal
from urllib.parse import parse_qs, quote, urlsplit

import httpx

from .bog_data import ghana_real_gdp

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a basic arithmetic expression. No variables or functions.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "e.g. (17 * 23) / 4"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "current_time",
            "description": "Return the current local date and time with the timezone offset.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch a public http(s) URL and return its readable text.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string", "description": "Public http or https URL"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the public web with DuckDuckGo and return the top results.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
]

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def calculate(expression: str) -> float:
    if not expression or len(expression) > 200:
        raise ValueError("expression must be 1-200 characters")
    tree = ast.parse(expression, mode="eval")

    def evaluate(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent is too large")
            value = _BIN_OPS[type(node.op)](left, right)
            if not isinstance(value, (int, float)) or not -1e12 <= value <= 1e12:
                raise ValueError("intermediate result is too large or not real")
            return value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        raise ValueError("only numbers, parentheses and + - * / // % ** are allowed")

    value = evaluate(tree.body)
    if abs(value) > 1e12:
        raise ValueError("result is too large")
    return value


# Only these operator-reviewed public documentation hosts may be opened.
# Third-party search result links are only shown to the user; never fetched
# automatically by the agent. The search providers below are fixed endpoints.
DOC_HOSTS = frozenset({"docs.python.org", "developer.mozilla.org", "docs.godotengine.org"})
SEARCH_URL = "https://html.duckduckgo.com/html/"
REFERENCE_URL = "https://en.wikipedia.org/w/rest.php/v1/search/page"
FED_FOMC_PREFIX = "https://www.federalreserve.gov/newsevents/pressreleases/monetary"
ONS_ORIGIN = "https://www.ons.gov.uk"
_ONS_LOOKUP_TIMEOUT = 12.0
ONS_CPI_PATH = "/economy/inflationandpriceindices/bulletins/consumerpriceinflation/"
_MONTHS = ("january february march april may june july august september october november december").split()
_ONS_RELEASE = r"(?P<month>" + "|".join(_MONTHS) + r")(?P<year>20[0-9]{2})"


def _url_parts(url: str):
    try:
        parsed = urlsplit(url)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username
                or parsed.password or parsed.port not in (None, 443)
                or any(char.isspace() or ord(char) < 32 for char in url)
                or chr(92) in url):
            return None
        return parsed
    except ValueError:
        return None


def _plain(text: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", text)).split())


async def _read(url: str, *, params: dict | None = None, cap: int = 256_000) -> str:
    async with asyncio.timeout(8):
        async with httpx.AsyncClient(follow_redirects=False, timeout=5.0) as client:
            async with client.stream(
                "GET", url, params=params, headers={"User-Agent": "Graile/2.0 (local assistant)"}
            ) as response:
                # In particular, a challenge page (202) isn't a search result.
                if response.status_code != 200:
                    raise ValueError(f"provider returned HTTP {response.status_code}")
                body = bytearray()
                async for chunk in response.aiter_bytes(4096):
                    if len(body) + len(chunk) > cap:
                        body.extend(chunk[:cap - len(body)])
                        break
                    body.extend(chunk)
    return body.decode("utf-8", "replace")


async def fetch_url(url: str) -> dict:
    parsed = _url_parts(url)
    if len(url) > 500 or parsed is None or parsed.hostname not in DOC_HOSTS:
        raise ValueError("page reading supports HTTPS on approved public documentation sites only")
    if parsed.query:
        raise ValueError("remove query parameters before opening the documentation page")
    body = await _read(parsed._replace(fragment="").geturl())
    body = re.sub(r"(?is)<(script|style|nav|header).*?</\1>", " ", body)
    text = _plain(body)
    if not text:
        return {"error": "The page had no readable text."}
    return {"url": url, "text": text[:600], "truncated": len(text) > 600}


_ABBREVIATION_END = re.compile(
    r"\b(?:[a-z]\.[a-z]|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|dr|mr|mrs|ms|prof)\.$",
    re.I | re.ASCII,
)


def _short_excerpt(text: str, cap: int = 128) -> str:
    plain = _plain(text)
    if len(plain) <= cap:
        return plain
    leading = plain[:cap]
    ends = [
        end for end in re.finditer(r"[.!?](?=\s|$)", leading)
        if not _ABBREVIATION_END.search(leading[:end.end()])
    ]
    if ends:
        return leading[:ends[-1].end()]
    prefix = leading.rsplit(" ", 1)[0] if " " in leading else leading
    return prefix.rstrip(" ,;:") + "…"


SEARCH_EXCERPT_LIMIT = 270


def _ddg_results(body: str) -> list[dict]:
    results = []
    pattern = re.compile(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', re.S)
    snippet_pattern = re.compile(r'class="result__snippet"[^>]*>(.*?)</a>', re.S)
    matches = list(pattern.finditer(body))
    for index, match in enumerate(matches):
        link = html.unescape(match.group(1))
        if link.startswith("//duckduckgo.com/l/?") or link.startswith("/l/?"):
            link = parse_qs(urlsplit(link).query).get("uddg", [""])[0]
        if len(link) > 350 or not _url_parts(link) or any(row["url"] == link for row in results):
            continue
        title = _plain(match.group(2))[:96]
        if title:
            end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
            snippet = snippet_pattern.search(body, match.end(), end)
            results.append({"title": title, "url": link, "snippet": _short_excerpt(snippet.group(1), SEARCH_EXCERPT_LIMIT) if snippet else ""})
        if len(results) == 3:
            break
    return results


async def web_search(query: str) -> dict:
    query = " ".join(query.split())
    if not 1 <= len(query) <= 160:
        return {"error": "Use a public search query of 1–160 characters."}
    primary_failed = False
    try:
        results = _ddg_results(await _read(SEARCH_URL, params={"q": query}))
        if results:
            return {"provider": "DuckDuckGo", "results": results}
    except (httpx.HTTPError, ValueError, TimeoutError):
        primary_failed = True
    try:
        body = await _read(REFERENCE_URL, params={"q": query, "limit": 3})
        pages = json.loads(body).get("pages", [])
        results = [
            {"title": p["title"][:96],
             "url": "https://en.wikipedia.org/wiki/" + quote(p["key"], safe="()_"),
             "snippet": _short_excerpt(p.get("excerpt") or "", SEARCH_EXCERPT_LIMIT)}
            for p in pages[:3]
        ]
        return {
            "provider": "Wikipedia (limited fallback)",
            "results": results,
            "note": "General web search was unavailable." if primary_failed else "General search returned no results.",
        }
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError, TimeoutError):
        return {"error": "Online search is unavailable right now. No sources were verified."}


_ONS_CANONICAL = re.compile(
    r'<link\b[^>]*\brel=["\']canonical["\'][^>]*\bhref=["\']([^"\']+)["\']',
    re.I | re.ASCII,
)
_ONS_HEADLINE_CPI = re.compile(
    r"\bThe Consumer Prices Index \(CPI\) (rose by|fell by|was) "
    r"([0-9]{1,3}(?:\.[0-9]{1,3})?)% in the 12 months to "
    r"([A-Za-z]+) (20[0-9]{2})(?=[.,; ]|$)",
    re.I | re.ASCII,
)


_ONS_CORE_CPI = re.compile(
    r"\bCore CPI \(CPI excluding energy, food, alcohol,? and tobacco\) (rose by|fell by|was) "
    r"([0-9]{1,3}(?:\.[0-9]{1,3})?)% in the 12 months to "
    r"([A-Za-z]+) (20[0-9]{2})(?=[.,; ]|$)",
    re.I | re.ASCII,
)


def _release_html(body: str) -> str:
    return re.sub(r"(?is)<!--.*?-->|<(script|style|nav|header)\b.*?</\1>", " ", body)


def _ons_cpi_release(body: str, leaf: str, metric: str = "headline") -> dict:
    """Return a dated, cited figure only if the bulletin identifies a single rate."""
    pattern = {"headline": _ONS_HEADLINE_CPI, "core": _ONS_CORE_CPI}.get(metric)
    if pattern is None:
        return {"error": "The requested ONS inflation measure is not supported."}
    label = "core CPI" if metric == "core" else "CPI"
    failed = {"error": f"I couldn’t verify the UK annual {label} rate from the official ONS bulletin."}
    clean = _release_html(body)
    canonical = _ONS_CANONICAL.search(clean)
    if canonical is None:
        return failed
    path = canonical[1].removeprefix(ONS_ORIGIN)
    if not path.startswith(ONS_CPI_PATH):
        return failed
    dated_leaf = path.removeprefix(ONS_CPI_PATH)
    period = re.fullmatch(_ONS_RELEASE, dated_leaf)
    if period is None or (leaf != "latest" and leaf != dated_leaf):
        return failed
    month, year = period["month"].title(), period["year"]
    exact = {
        ("-" if match[1].casefold() == "fell by" else "") + match[2]: match[0]
        for match in pattern.finditer(_plain(clean))
        if match[3].casefold() == month.casefold() and match[4] == year
    }
    if len(exact) != 1:
        return failed
    percent, clause = next(iter(exact.items()))
    return {
        "provider": "Office for National Statistics",
        "answer": f"UK annual {label} inflation was {percent}% in {month} {year}. [W1]",
        "results": [{
            "title": f"ONS consumer price inflation bulletin: {month} {year}",
            "url": ONS_ORIGIN + path, "snippet": clause + ".",
        }],
    }


async def ons_uk_cpi(leaf: str, metric: str = "headline") -> dict:
    if metric not in {"headline", "core"}:
        return {"error": "The requested ONS inflation measure is not supported."}
    if leaf != "latest" and not re.fullmatch(_ONS_RELEASE, leaf):
        return {"error": "The requested ONS release period is not supported."}
    url = ONS_ORIGIN + ONS_CPI_PATH + leaf
    try:
        async with asyncio.timeout(_ONS_LOOKUP_TIMEOUT):
            try:
                body = await _read(url)
            except (httpx.TimeoutException, TimeoutError):
                # Retry only this fixed public GET; both attempts share a deadline.
                body = await _read(url)
    except (httpx.HTTPError, ValueError, TimeoutError):
        return {"error": "I couldn’t read the official ONS bulletin to verify that figure."}
    return _ons_cpi_release(body, leaf, metric)


_FED_RELEASE_DATE = re.compile(
    r'<p\s+class=["\']article__time["\'][^>]*>([^<]*)</p>', re.I | re.ASCII,
)
_FED_BOUND = r"[0-9]{1,2}(?:\.[0-9]{1,3}|[- ][1-7]/[248]|[¼½¾])?"
_FED_STEP = r"(?:[1-7]/[248]|" + _FED_BOUND + r")"
_FED_DECISION = re.compile(
    r"\bthe Committee decided to (?P<action>maintain|raise|lower) the target range for the federal funds rate "
    r"(?:by " + _FED_STEP + r" percentage points? to |at |to )"
    r"(?P<low>" + _FED_BOUND + r")(?:%| percent)?(?: to | *[–—] *)"
    r"(?P<high>" + _FED_BOUND + r") ?(?:percent\b|%)", re.I | re.ASCII,
)


def _fed_rate_bound(value: str) -> Decimal:
    if value[-1] in "¼½¾":
        return Decimal(value[:-1]) + {"¼": Decimal(".25"), "½": Decimal(".5"), "¾": Decimal(".75")}[value[-1]]
    if "/" in value:
        whole, numerator, denominator = map(int, re.split(r"[- /]", value))
        if numerator >= denominator:
            raise ValueError("invalid mixed fraction")
        return Decimal(whole) + Decimal(numerator) / Decimal(denominator)
    return Decimal(value)


def _fed_cited_range(body: str, day: date, url: str) -> dict:
    clean = _release_html(body)
    page_date = _FED_RELEASE_DATE.search(clean)
    failed = {"error": "The dated FOMC release did not verify its target range."}
    expected = f"{_MONTHS[day.month - 1].title()} {day.day}, {day.year}"
    if not page_date or _plain(page_date[1]) != expected:
        return failed
    plain = _plain(clean)
    if "Federal Reserve issues FOMC statement" not in plain:
        return failed
    try:
        decisions = {
            (match["action"].casefold(), _fed_rate_bound(match["low"]), _fed_rate_bound(match["high"]))
            for match in _FED_DECISION.finditer(plain)
        }
    except ValueError:
        return failed
    if len(decisions) != 1:
        return failed
    action, low, high = decisions.pop()
    if not 0 <= low < high <= 25:
        return failed

    def percentage(n: Decimal) -> str:
        return f"{n:.2f}%" if n == round(n, 2) else f"{n:.3f}%"

    bounds = f"{percentage(low)}–{percentage(high)}"
    verb = {"maintain": "kept", "raise": "raised", "lower": "lowered"}[action]
    preposition = "at" if action == "maintain" else "to"
    sentence = f"On {expected}, the Fed {verb} its federal funds target range {preposition} {bounds}."
    return {
        "provider": "Federal Reserve",
        "answer": sentence + " [W1]",
        "results": [{
            "title": f"FOMC statement: {expected}",
            "url": url,
            "snippet": f"Normalized from the official statement: {sentence}",
        }],
    }


async def fed_target_range(period: str) -> dict:
    if not re.fullmatch(r"20[0-9]{2}-[0-9]{2}-[0-9]{2}", period):
        return {"error": "The Fed meeting date must be in YYYY-MM-DD format."}
    try:
        day = date.fromisoformat(period)
        url = FED_FOMC_PREFIX + f"{day:%Y%m%d}a.htm"
        body = await _read(url)
    except (httpx.HTTPError, ValueError, TimeoutError):
        return {"error": "I couldn’t verify an official FOMC release for that date."}
    return _fed_cited_range(body, day, url)


_PLAIN_NUMBER = r"[+-]?(?:[0-9]{1,12}(?:\.[0-9]{1,8})?|\.[0-9]{1,8})"
_NUMBER_ONLY = r"(?P<number_only>[?.] +(?:reply|answer) with (?:the )?number only[.!]?)"
_PERCENT_OF = re.compile(
    r"^(?:(?:what is|what's|calculate|compute) )?(?P<rate>" + _PLAIN_NUMBER
    + r") *(?:%|percent|per cent) of (?P<base>" + _PLAIN_NUMBER + r")"
    + r"(?:" + _NUMBER_ONLY + r"|[?.!]?)$", re.I | re.ASCII,
)
_NUMBER_ONLY_EXPRESSION = re.compile(
    r"^(?:(?:what is|what's|calculate|compute) )?(?P<expression>[0-9+*/%(). -]{1,160})"
    + _NUMBER_ONLY + r"$", re.I | re.ASCII,
)


_DATE_OFFSET = re.compile(
    r"^what date is (?P<days>[0-9]{1,4}) days? (?P<direction>before|after) "
    r"(?P<date>[A-Za-z]{3,9} [0-9]{1,2},? [0-9]{4}|[0-9]{4}-[0-9]{2}-[0-9]{2})"
    r"\? (?:reply|answer) in YYYY-MM-DD only[.!]?$", re.I | re.ASCII,
)


def date_offset_answer(prompt: str) -> str | None:
    if len(prompt) > 160:
        return None
    match = _DATE_OFFSET.fullmatch(" ".join(prompt.split()))
    if not match:
        return None
    date_text = match["date"].replace(",", "")
    for fmt in ("%Y-%m-%d", "%B %d %Y", "%b %d %Y"):
        try:
            date = datetime.strptime(date_text, fmt).date()
            break
        except ValueError:
            continue
    else:
        return None
    days = int(match["days"]) * (-1 if match["direction"].lower() == "before" else 1)
    try:
        return (date + timedelta(days=days)).isoformat()
    except OverflowError:
        return None


_CALCULATE_WORDS = re.compile(r"\b(calculate|calculator|compute|arithmetic)\b", re.I)
_CLOCK_QUERY = re.compile(
    r"^(?:please,? )?(?:(?:tell me |what is |what's )?(?:the )?"
    r"(?:(?:current |local )?(?:time|date)|today's date)(?: (?:today|now|right now|in UTC))?"
    r"|what (?:time|date|day)(?: is it)?(?: (?:today|now|right now|in UTC))?)[?.!]*$",
    re.I | re.ASCII,
)
_SEARCH = re.compile(
    r"^\s*(?:please\s+)?(?:search(?: the web| online)?(?: for)?|web search(?: for)?|look up|google)\s+(.+)$", re.I
)
_RECOGNITION = re.compile(r"^\s*do you know (?:who )?([A-Za-z0-9_.@ -]{2,48}?)(?: is)?[?!.]*\s*$", re.I)
_CATALOG_COMPARISON = re.compile(
    r"""^\s*I mean (?P<artist>[\w -]{2,48})[.!] +Are ["'“‘](?P<left>[\w &.,!?’()-]{1,42})["'”’] """
    r"""and ["'“‘](?P<right>[\w &.,!?’()-]{1,42})["'”’] the same (?:recording|song|track)\?\s*$""",
    re.I,
)
_OPEN_PAGE = re.compile(r"^\s*(?:please\s+)?(?:read|open|summarize)\s+(https://\S+)\s*$", re.I)
_CODE_OR_PRIVATE = re.compile(r"(?i)\b(?:api[ _-]?key|password|secret|token|bearer)\b|[`<>]|[\w.+-]+@[\w.-]+\.[a-z]{2,}")


_PUBLIC_FACT = re.compile(
    r"^\s*(?:do you know(?: who)?|who is|who was|what is|what was|what are|where is|when was) (?P<topic>[\w -]{2,60})[?.!]*\s*$",
    re.I,
)
_PRIVATE_OR_ACTION_WORDS = re.compile(
    r"\b(?:i|me|my|mine|we|our|ours|you|your|he|her|she|they|his|their|address|phone|email|"
    r"contact|private|personally|exploit|malware|attack|weapon|hack|how|why|if|whether)\b", re.I
)


def uncertainty_query(text: str) -> str | None:
    """Extract a bounded public fact topic, never conversation history or model-generated text."""
    match = _PUBLIC_FACT.fullmatch(text)
    if not match:
        return None
    topic = " ".join(match["topic"].split())
    if topic.casefold().endswith(" is"):
        topic = topic[:-3].rstrip()
    if (not topic or len(topic.split()) > 6 or any(ch.isdigit() or ch == "_" for ch in topic)
            or _PRIVATE_OR_ACTION_WORDS.search(topic) or _CODE_OR_PRIVATE.search(topic)):
        return None
    return topic


_WEB_FOLLOWUP = re.compile(
    r"^(?:(?:can|could|would) you )?(?:please )?(?:"
    r"(?:check|verify|look up|research) (?:that|it|this) (?:online|on the web)"
    r"|look (?:that|it|this) up(?: online| on the web)?"
    r"|(?:search|search online|search the web) for (?:that|it|this))[?.!]*$",
    re.I | re.ASCII,
)
_UNCLEAR_TOPIC = re.compile(r"\b(?:and|or|this|that|these|those|it|them)\b", re.I)


def is_web_followup(text: str) -> bool:
    return bool(_WEB_FOLLOWUP.fullmatch(" ".join(text.split())))


def web_followup_route(prior_question: str) -> dict | None:
    """Resolve a named public topic without copying a chat turn to a provider."""
    direct = route_tool(prior_question, allow_web=True)
    if direct and (direct.get("bounded_public_fact")
                   or direct["name"] in {"ons_uk_cpi", "fed_target_range", "ghana_real_gdp"}):
        return direct
    topic = uncertainty_query(prior_question)
    if topic and not _UNCLEAR_TOPIC.search(topic):
        return {"name": "web_search", "arguments": json.dumps({"query": topic}),
                "bounded_public_fact": True}
    return None


_PUBLIC_CENTRAL_BANKS = {
    "bank of ghana": "Bank of Ghana",
    "bank of england": "Bank of England",
    "bank of canada": "Bank of Canada",
    "european central bank": "European Central Bank",
    "central bank of nigeria": "Central Bank of Nigeria",
    "reserve bank of australia": "Reserve Bank of Australia",
    "us federal reserve": "US Federal Reserve",
    "federal reserve": "US Federal Reserve",
}
_AS_OF_DATE = r"(?: as of (?P<date>[A-Za-z]{3,9} [0-9]{1,2},? 20[0-9]{2}))?"
_PUBLIC_RATE = re.compile(
    r"^(?:what is|what's) (?:the )?(?:current|latest) "
    r"(?P<bank>" + "|".join(map(re.escape, _PUBLIC_CENTRAL_BANKS)) + r") "
    r"(?P<rate>monetary policy rate|policy rate|base rate|interest rate)"
    + _AS_OF_DATE + r"\??$", re.I | re.ASCII
)
_INFLATION_RATE = r"(?:(?:headline|annual|year-on-year) )?(?:CPI )?inflation rate"
_PUBLIC_GH_INFLATION = re.compile(
    r"^(?:what is|what's) (?:Ghana's (?:current|latest) " + _INFLATION_RATE
    + r"|the (?:current|latest) " + _INFLATION_RATE + r" in Ghana)"
    + _AS_OF_DATE + r"\??$", re.I | re.ASCII,
)
_OFFICIAL_RELEASE_END = r"(?:\?(?: (?:Name the month and cite|Cite) the official release[.!]?)?)?$"
_PUBLIC_UK_CPI_DATED = re.compile(
    r"^what was (?:the )?(?:UK(?:'s)? annual CPI inflation(?: rate)?|"
    r"annual CPI inflation(?: rate)? in the UK) in (?P<month>"
    + "|".join(_MONTHS) + r") (?P<year>20[0-9]{2})" + _OFFICIAL_RELEASE_END, re.I | re.ASCII,
)
_PUBLIC_UK_CPI_LATEST = re.compile(
    r"^(?:what is|what's) (?:the )?(?:UK(?:'s)? (?:current|latest) annual CPI inflation(?: rate)?|"
    r"(?:current|latest) annual CPI inflation(?: rate)? in the UK)"
    + _OFFICIAL_RELEASE_END, re.I | re.ASCII,
)


def _ons_route(text: str) -> str | None:
    if len(text) > 160 or "\n" in text or "\r" in text:
        return None
    normalized = " ".join(text.replace("’", "'").split())
    if dated := _PUBLIC_UK_CPI_DATED.fullmatch(normalized):
        return dated["month"].casefold() + dated["year"]
    return "latest" if _PUBLIC_UK_CPI_LATEST.fullmatch(normalized) else None


_CORE_CPI_END = r"[?.!]?(?: Cite (?:ONS|the official release)(?:, not headline CPI)?[.!]?)?"
_PUBLIC_UK_CORE_CPI_DATED = re.compile(
    r"^(?:what was|search online for) (?:the )?(?:UK(?:'s)? annual core CPI inflation(?: rate)?|"
    r"annual core CPI inflation(?: rate)? in the UK) (?:in|for) (?P<month>"
    + "|".join(_MONTHS) + r") (?P<year>20[0-9]{2})" + _CORE_CPI_END + "$",
    re.I | re.ASCII,
)
_PUBLIC_UK_CORE_CPI_LATEST = re.compile(
    r"^(?:what is|what's|search online for) (?:the )?UK(?:'s)? (?:current|latest) "
    r"annual core CPI inflation(?: rate)?" + _CORE_CPI_END + "$", re.I | re.ASCII,
)


def _ons_core_route(text: str) -> str | None:
    if len(text) > 160 or "\n" in text or "\r" in text:
        return None
    normalized = " ".join(text.replace("’", "'").split())
    if date := _PUBLIC_UK_CORE_CPI_DATED.fullmatch(normalized):
        return date["month"].casefold() + date["year"]
    return "latest" if _PUBLIC_UK_CORE_CPI_LATEST.fullmatch(normalized) else None


_FED_DATE_WORDS = r"(?P<month>" + "|".join(_MONTHS) + r") (?P<day>[0-9]{1,2}),? (?P<year>20[0-9]{2})"
_PUBLIC_FED_DATED = re.compile(
    r"^what federal funds(?: rate)? target range did the Fed (?:maintain|set|announce) at its "
    + _FED_DATE_WORDS + r" meeting" + _OFFICIAL_RELEASE_END, re.I | re.ASCII,
)
_PUBLIC_FED_ON = re.compile(
    r"^what was the (?:Fed's )?federal funds(?: rate)? target range (?:on|after) "
    + _FED_DATE_WORDS + _OFFICIAL_RELEASE_END, re.I | re.ASCII,
)


def _fed_route(text: str) -> str | None:
    if len(text) > 160 or "\n" in text or "\r" in text:
        return None
    normalized = " ".join(text.replace("’", "'").split())
    match = _PUBLIC_FED_DATED.fullmatch(normalized) or _PUBLIC_FED_ON.fullmatch(normalized)
    if match is None:
        return None
    try:
        return date(int(match["year"]), _MONTHS.index(match["month"].casefold()) + 1, int(match["day"])).isoformat()
    except ValueError:
        return None


_GDP_YOY = r"year(?:[- ]on[- ]|[- ]over[- ])year"
_GH_GDP_QUESTION = (
    r"(?:how fast did Ghana's real GDP grow " + _GDP_YOY
    + r"|what was Ghana's real GDP growth " + _GDP_YOY + r") in "
)
_PUBLIC_GH_GDP = re.compile(
    r"^" + _GH_GDP_QUESTION + r"(?:Q(?P<q>[1-4]) (?P<year>20[0-9]{2})|the latest published quarter)"
    + _OFFICIAL_RELEASE_END, re.I | re.ASCII,
)


def _ghana_gdp_route(text: str) -> str | None:
    if len(text) > 160 or "\n" in text or "\r" in text:
        return None
    normalized = " ".join(text.replace("’", "'").split())
    match = _PUBLIC_GH_GDP.fullmatch(normalized)
    if not match:
        return None
    return f"{match['year']}Q{match['q']}" if match["year"] else "latest"


_PUBLIC_COMPETITIONS = {
    "fifa men's world cup": "FIFA Men's World Cup",
    "fifa women's world cup": "FIFA Women's World Cup",
    "fifa world cup": "FIFA World Cup",
    "uefa champions league": "UEFA Champions League",
    "africa cup of nations": "Africa Cup of Nations",
    "copa america": "Copa America",
}
_PUBLIC_FINAL = re.compile(
    r"^who won (?:the )?(?P<year>20[0-9]{2}) "
    r"(?P<event>" + "|".join(map(re.escape, _PUBLIC_COMPETITIONS)) + r") final"
    r"(?:,? and what was the (?:final )?score)?\??$", re.I | re.ASCII
)


_PUBLIC_MISSION_MILESTONE = re.compile(
    r"^(?:when|(?:on )?what date) did (?:NASA's )?Artemis (?P<number>VIII|VII|VI|IV|V|III|II|I) "
    r"(?P<milestone>launch|splash down)\??$", re.I | re.ASCII,
)


def _search_month_window(raw: str) -> str | None:
    for fmt in ("%B %d %Y", "%b %d %Y"):
        try:
            as_of = datetime.strptime(raw.replace(",", ""), fmt)
            break
        except ValueError:
            continue
    else:
        return None
    prior = as_of.replace(day=1) - timedelta(days=1)
    prior_month = f"{prior:%B}" if prior.year == as_of.year else f"{prior:%B %Y}"
    return f"{as_of:%Y %B} {prior_month}"


def current_public_query(text: str) -> str | None:
    """Build narrow, predefined searches without forwarding arbitrary wording."""
    if len(text) > 160 or "\n" in text or "\r" in text:
        return None
    text = " ".join(text.replace("’", "'").split())
    if rate := _PUBLIC_RATE.fullmatch(text):
        bank = _PUBLIC_CENTRAL_BANKS[rate["bank"].casefold()]
        query = f"{bank} {rate['rate'].casefold()} latest official decision"
        if raw := rate["date"]:
            months = _search_month_window(raw)
            return f"{bank} {rate['rate'].casefold()} decision {months}" if months else None
        return query
    if inflation := _PUBLIC_GH_INFLATION.fullmatch(text):
        query = "Ghana Statistical Service headline CPI inflation latest"
        if raw := inflation["date"]:
            months = _search_month_window(raw)
            return f"{query} {months} percentage" if months else None
        return f"{query} percentage"
    if final := _PUBLIC_FINAL.fullmatch(text):
        event = _PUBLIC_COMPETITIONS[final["event"].casefold()]
        return f"{final['year']} {event} final winner and score official result"
    if mission := _PUBLIC_MISSION_MILESTONE.fullmatch(text):
        event = "launch" if mission["milestone"].casefold() == "launch" else "splashdown"
        return f"NASA Artemis {mission['number'].upper()} {event} date mission report"
    return None


def _expression_from(text: str) -> str | None:
    lowered = text.lower()
    for phrase in (
        "use the calculate tool",
        "calculate",
        "calculator",
        "compute",
        "what is",
        "what's",
        "please",
        "?",
    ):
        lowered = lowered.replace(phrase, " ")
    if "date" in lowered or "time" in lowered:
        return None
    runs = re.findall(r"[0-9\s.+\-*/()%^]+", lowered)
    candidates = [
        run.strip()
        for run in runs
        if re.search(r"\d", run) and re.search(r"[+\-*/%^]", run)
    ]
    if not candidates:
        return None
    expression = max(candidates, key=len).strip(" .").rstrip("+-*/%^")
    if re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", expression):
        return None
    return expression if re.search(r"[+\-*/%^]", expression) else None


def route_tool(text: str, allow_web: bool = False, *, after_disambiguation: bool = False) -> dict | None:
    """Pick a tool for explicit requests and narrowly recognized public facts."""
    lowered = text.lower()
    if allow_web and (period := _ons_core_route(text)):
        return {"name": "ons_uk_cpi", "arguments": json.dumps({"period": period, "metric": "core"})}
    explicit_search = _SEARCH.fullmatch(text)
    if explicit_search and allow_web:
        query = explicit_search.group(1).strip()
        if _CODE_OR_PRIVATE.search(query):
            return {"name": "web_search", "arguments": "{}"}
        return {"name": "web_search", "arguments": json.dumps({"query": query})}
    explicit_page = _OPEN_PAGE.fullmatch(text)
    if explicit_page and allow_web:
        return {"name": "fetch_url", "arguments": json.dumps({"url": explicit_page.group(1)})}
    if allow_web and (period := _ons_route(text)):
        return {"name": "ons_uk_cpi", "arguments": json.dumps({"period": period})}
    if allow_web and (period := _fed_route(text)):
        return {"name": "fed_target_range", "arguments": json.dumps({"period": period})}
    if allow_web and (period := _ghana_gdp_route(text)):
        return {"name": "ghana_real_gdp", "arguments": json.dumps({"period": period})}
    if allow_web and (query := current_public_query(text)):
        return {"name": "web_search", "arguments": json.dumps({"query": query}), "bounded_public_fact": True}
    if allow_web and after_disambiguation:
        comparison = _CATALOG_COMPARISON.fullmatch(text)
        if comparison:
            terms = [" ".join(comparison[group].split()) for group in ("artist", "left", "right")]
            query = " ".join([*terms, "tracklist"])
            if all(terms) and not _CODE_OR_PRIVATE.search(query):
                return {"name": "web_search", "arguments": json.dumps({"query": query}),
                        "catalog_comparison": (terms[1], terms[2])}
    clean = " ".join(text.replace("’", "'").split())
    if percent := _PERCENT_OF.fullmatch(clean):
        expression = f"({percent['rate']} * {percent['base']}) / 100"
        return {"name": "calculate", "arguments": json.dumps({"expression": expression}),
                "number_only": bool(percent["number_only"])}
    if exact := _NUMBER_ONLY_EXPRESSION.fullmatch(clean):
        expression = exact["expression"].strip()
        if not re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", expression):
            return {"name": "calculate", "arguments": json.dumps({"expression": expression}),
                    "number_only": True}
    math_question = (
        _CALCULATE_WORDS.search(lowered)
        or re.match(r"^\s*(what is|what's|how much is)\b", lowered)
        or re.fullmatch(r"\s*[\d\s.+\-*/()%^]+\s*", text)
    )
    if math_question:
        expression = _expression_from(text)
        if expression:
            return {
                "name": "calculate",
                "arguments": json.dumps({"expression": expression}),
            }
    if _CLOCK_QUERY.fullmatch(clean):
        return {"name": "current_time", "arguments": "{}"}
    recognition = _RECOGNITION.fullmatch(text)
    if allow_web and recognition:
        query = recognition.group(1).strip()
        # Only very short name/handle questions qualify for an automatic lookup.
        if len(query.split()) == 1 and not _CODE_OR_PRIVATE.search(query):
            return {"name": "web_search", "arguments": json.dumps({"query": query}), "identity_lookup": True}
    return None


async def execute_tool(name: str, arguments, allow_web: bool = False) -> dict:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            return {"error": "tool arguments were not valid JSON"}
    if not isinstance(arguments, dict):
        return {"error": "tool arguments must be an object"}
    if name in {"fetch_url", "web_search", "ons_uk_cpi", "fed_target_range", "ghana_real_gdp"} and not allow_web:
        return {"error": "Online tools are disabled."}
    try:
        if name == "calculate":
            return {"result": calculate(str(arguments.get("expression", "")))}
        if name == "current_time":
            return {"time": datetime.now().astimezone().isoformat(timespec="seconds")}
        if name == "fetch_url":
            return await fetch_url(str(arguments.get("url", "")))
        if name == "web_search":
            return await web_search(str(arguments.get("query", "")))
        if name == "ons_uk_cpi":
            return await ons_uk_cpi(str(arguments.get("period", "")), str(arguments.get("metric", "headline")))
        if name == "fed_target_range":
            return await fed_target_range(str(arguments.get("period", "")))
        if name == "ghana_real_gdp":
            return await ghana_real_gdp(str(arguments.get("period", "")), _read)
    except Exception as exc:
        return {"error": str(exc) if isinstance(exc, ValueError) else "The tool could not complete the request."}
    return {"error": f"unknown tool: {name}"}
