"""Bounded lookup of overall real GDP growth in the Bank of Ghana data summary."""

from __future__ import annotations

import asyncio
from datetime import datetime
from html.parser import HTMLParser
from io import BytesIO
import re

import httpx

BANK_ORIGIN = "https://www.bog.gov.gh"
DATA_ARCHIVE = BANK_ORIGIN + "/monetary-policy/summary-of-economic-and-financial-data/"
PDF_CAP = 2_000_000

_REPORT = re.compile(
    re.escape(BANK_ORIGIN) + r"/wp-content/uploads/(20[0-9]{2})/(0[1-9]|1[0-2])/"
    r"Summary-of-(?:Macro)?Economic-and-Financial-Data-([A-Za-z]+)-(20[0-9]{2})(?:-[0-9]{1,2})?\.pdf",
    re.I | re.ASCII,
)
_PERIOD = re.compile(r"20[0-9]{2}Q[1-4]", re.ASCII)
_MONTH_COLUMN = re.compile(r"20[0-9]{2}:(?:0[1-9]|1[0-2])", re.ASCII)
_ROW = re.compile(r"Overall GDP \(incl\.? oil,\s*%\)\s+(.+)", re.I | re.ASCII)
_RATE = re.compile(r"[+\-−]?[0-9]{1,3}(?:\.[0-9]{1,3})?", re.ASCII)
# PDF text extraction exposes the report's dot placeholders as separate glyphs.
_EMPTY_CELL = re.compile(r"·\s*·\s*·|\.\.\.|…")
_YOY_HEADING = "Quarterly Year-on-Year Growth (Real)"


class _AnchorLinks(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.urls = set()

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        for name, value in attrs:
            if name == "href" and value and _REPORT.fullmatch(value):
                self.urls.add(value)


def newest_report(archive: str) -> tuple[str, str, str] | None:
    """Choose one dated Bank report; only exact, reviewed-origin paths qualify."""
    parser = _AnchorLinks()
    parser.feed(archive)
    eligible = []
    for url in parser.urls:
        y, month, named_month, label_year = _REPORT.fullmatch(url).groups()
        try:
            labelled = datetime.strptime(f"{named_month} {label_year}", "%B %Y")
        except ValueError:
            continue
        if labelled.strftime("%Y/%m") != f"{y}/{month}":
            continue
        eligible.append((f"{y}{month}", url, named_month.title(), y))
    if not eligible:
        return None
    latest = max(row[0] for row in eligible)
    matches = [row for row in eligible if row[0] == latest]
    if len(matches) != 1:
        return None
    _, url, month, year = matches[0]
    return url, month, year


def growth_rows(text: str) -> dict[str, str]:
    """Match the labelled real YoY total row one-to-one with its date columns."""
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    sections = [i for i, line in enumerate(lines) if line == "2. Real Sector Indicators"]
    growth = [i for i, line in enumerate(lines) if line == _YOY_HEADING]
    if len(sections) != 1 or len(growth) != 1 or not sections[0] + 1 < growth[0] < len(lines) - 1:
        return {}
    columns = lines[sections[0] + 1].split()
    if not columns or len(columns) > 30 or sorted(set(columns)) != columns:
        return {}
    if not all(_MONTH_COLUMN.fullmatch(column) for column in columns):
        return {}
    row = _ROW.fullmatch(lines[growth[0] + 1])
    if row is None:
        return {}
    values = _EMPTY_CELL.sub(" MISSING ", row[1]).split()
    if len(columns) != len(values) or any(
        value != "MISSING" and not _RATE.fullmatch(value) for value in values
    ):
        return {}
    result = {}
    for column, value in zip(columns, values, strict=True):
        year, month = column.split(":")
        month_number = int(month)
        if value == "MISSING":
            continue
        # A non-empty value in a non-quarter-end month signals misalignment.
        if month_number not in (3, 6, 9, 12):
            return {}
        result[f"{year}Q{month_number // 3}"] = value.replace("−", "-")
    return result


async def _download_pdf(url: str) -> bytes:
    if not _REPORT.fullmatch(url):
        raise ValueError("Unrecognized public report URL.")
    async with asyncio.timeout(35):
        async with httpx.AsyncClient(follow_redirects=False, timeout=12) as client:
            async with client.stream("GET", url, headers={
                "User-Agent": "Graile/2.0 (local assistant)", "Accept": "application/pdf",
            }) as response:
                if response.status_code != 200:
                    raise ValueError("The official report was not available.")
                raw_length = response.headers.get("content-length")
                if raw_length is not None and (not raw_length.isascii() or not raw_length.isdigit()
                                               or len(raw_length) > 9 or int(raw_length) > PDF_CAP):
                    raise ValueError("The report exceeds the size limit.")
                data = bytearray()
                async for chunk in response.aiter_bytes(16_384):
                    if len(data) + len(chunk) > PDF_CAP:
                        raise ValueError("The report exceeds the size limit.")
                    data.extend(chunk)
    if not data.startswith(b"%PDF-"):
        raise ValueError("The publisher did not return a PDF.")
    return bytes(data)


def _read_rows(pdf: bytes) -> tuple[int, dict[str, str]] | None:
    from pypdf import PdfReader

    if not pdf.startswith(b"%PDF-") or len(pdf) > PDF_CAP:
        return None
    doc = PdfReader(BytesIO(pdf), strict=True)
    if doc.is_encrypted or not 1 <= len(doc.pages) <= 32:
        return None
    matches = []
    for index, page in enumerate(doc.pages[:6], start=1):
        values = growth_rows(page.extract_text()[:25_000])
        if values:
            matches.append((index, values))
    return matches[0] if len(matches) == 1 else None


async def ghana_real_gdp(period: str, fetch_index) -> dict:
    failure = {"error": "The Bank of Ghana summary did not verify this quarter's real GDP growth."}
    if period != "latest" and not _PERIOD.fullmatch(period):
        return failure
    report = newest_report(await fetch_index(DATA_ARCHIVE, cap=400_000))
    if report is None:
        return failure
    url, release_month, release_year = report
    extracted = await asyncio.to_thread(_read_rows, await _download_pdf(url))
    if extracted is None:
        return failure
    page, values = extracted
    quarter = max(values) if period == "latest" else period
    if quarter not in values:
        return failure
    label = f"Q{quarter[-1]} {quarter[:4]}"
    rate = values[quarter]
    sentence = f"Ghana’s real GDP growth was {rate}% year over year in {label}."
    return {
        "provider": "Bank of Ghana",
        "answer": sentence + " [W1]",
        "results": [{
            "title": f"Bank of Ghana data summary: {release_month} {release_year}",
            "url": f"{url}#page={page}",
            "snippet": f"{label}: {rate}%, overall GDP including oil, real year-over-year growth. See Table 2.",
        }],
    }
