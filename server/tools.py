"""Small, auditable tool set for the local agent loop."""

from __future__ import annotations

import asyncio
import ast
import html
import json
import operator
import re
from datetime import datetime, timedelta
from urllib.parse import parse_qs, quote, urlsplit

import httpx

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
    explicit_search = _SEARCH.fullmatch(text)
    if explicit_search and allow_web:
        query = explicit_search.group(1).strip()
        if _CODE_OR_PRIVATE.search(query):
            return {"name": "web_search", "arguments": "{}"}
        return {"name": "web_search", "arguments": json.dumps({"query": query})}
    explicit_page = _OPEN_PAGE.fullmatch(text)
    if explicit_page and allow_web:
        return {"name": "fetch_url", "arguments": json.dumps({"url": explicit_page.group(1)})}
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
    if name in {"fetch_url", "web_search"} and not allow_web:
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
    except Exception as exc:
        return {"error": str(exc) if isinstance(exc, ValueError) else "The tool could not complete the request."}
    return {"error": f"unknown tool: {name}"}
