import { webReferences } from "./markdown.js";

const TAG = String.raw`W[1-9]\d{0,3}`;
const GROUP = String.raw`\[(?:${TAG})(?:[ \t]*,[ \t]*(?:${TAG}))*\]`;
const SPACE = String.raw`[ \t]+`;
const MONTH = String.raw`(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?`;
const DAY = String.raw`\d{1,2}(?:st|nd|rd|th)?`;
const YEAR = String.raw`20\d{2}`;
const FULL_DATE = String.raw`(?:${MONTH}${SPACE}${DAY},?${SPACE}${YEAR}|${DAY}${SPACE}${MONTH},?${SPACE}${YEAR}|${YEAR}-\d{2}-\d{2})`;
const CITATIONS = String.raw`${SPACE}((?:${GROUP}(?!\()[ \t]*)+)`;
const YEAR_CLAIM = String.raw`\b(?:in|for|by|since|until)${SPACE}[*_]*(${YEAR})\b[*_]*(?:[ \t]*,?${SPACE}not${SPACE}${YEAR}\b)?`;
const DATE_CLAIM = String.raw`\b(?:on|by|since|until|from)${SPACE}[*_]*(${FULL_DATE})\b[*_]*`;
const PERCENT = String.raw`(?<![\w.,+−-])[+−-]?\d{1,6}(?:\.\d{1,6})?[ \t\u00a0\u202f]*(?:%|per[ \t]cent\b|percent\b)`;
const PERCENT_CLAIM = String.raw`[*_]*(${PERCENT})[*_]*`;
const PERCENT_IN_TEXT = new RegExp(PERCENT, "gi");
const RATE_CONTEXT = /\b(?:inflation|headline CPI|policy rate|base rate|interest rate|unemployment rate)\b/i;
const INEXACT_RATE = /(?:\b(?:about|around|roughly|approximately|near|almost|under|over|above|below|between|at least|at most|more than|less than|up to|or|and)|[~≈<>≤≥–—-])[ \t]*$/i;
const CLAIM_WITH_CITATION = new RegExp(
  String.raw`(?:${DATE_CLAIM}|${YEAR_CLAIM}|${PERCENT_CLAIM})${CITATIONS}`, "gi"
);
const FULL_DATE_IN_TEXT = new RegExp(String.raw`\b${FULL_DATE}\b`, "gi");
const NEGATED = /\b(?:not|never|won[’']t)(?:[ \t]+[A-Za-z]+){0,4}[ \t]+$/i;
const MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];

function dateKey(date) {
  let year, month, day;
  if (date.includes("-")) {
    [year, month, day] = date.split("-").map(Number);
  } else {
    const [first, second, last] = date.toLowerCase().replace(/[.,]/g, "").split(/\s+/);
    const [monthName, dayName] = /^\d/.test(first) ? [second, first] : [first, second];
    year = Number(last);
    month = MONTHS.indexOf(monthName.slice(0, 3)) + 1;
    day = Number.parseInt(dayName, 10);
  }
  if (month < 1 || month > 12 || day < 1 || day > new Date(Date.UTC(year, month, 0)).getUTCDate()) return null;
  return `${year}-${month}-${day}`;
}

function percentKey(percent) {
  return Number(percent.replace("−", "-").replace(/[ 	  ]*(?:%|per[ 	]cent|percent)$/i, ""));
}

// This checks only whether a date or exact rate appears in a cited excerpt.
// Even an exact match may describe an unrelated event in the source.
export function citationWarnings(content, sources) {
  const snippets = new Map(webReferences(sources).map(({ label, snippet }) => [label, snippet]));
  if (!snippets.size || typeof content !== "string") return [];
  const prose = content.slice(0, 32000)
    .replace(/```[\s\S]*?(?:```|$)|~~~[\s\S]*?(?:~~~|$)/g, "\n")
    .replace(/`+[^`\r\n]*`+|~~[^~\r\n]+~~/g, " ");
  const warnings = new Set();
  for (const line of prose.split(/\r?\n/)) {
    if (/^(?: {4}|\t)/.test(line)) continue;
    for (const match of line.matchAll(CLAIM_WITH_CITATION)) {
      const before = line.slice(0, match.index);
      if (NEGATED.test(before)) continue;
      const [, fullDate, year, percent, cited] = match;
      // Rate claims are narrow; skip calculations, approximate values and alternatives.
      const rateClause = before.slice(-100).split(/[!?;]|\.(?!\d)/).at(-1);
      const compactRange = percent?.startsWith("-") && /%[ 	]*$/.test(rateClause);
      if (percent && (!RATE_CONTEXT.test(rateClause) || INEXACT_RATE.test(rateClause) || compactRange)) continue;
      const fullKey = fullDate && dateKey(fullDate);
      if (fullDate && !fullKey) continue;
      const labels = [...new Set(cited.match(new RegExp(TAG, "g")))].filter((label) => snippets.has(label));
      const foundIn = fullDate
        ? (snippet) => [...snippet.matchAll(FULL_DATE_IN_TEXT)].some(([date]) => dateKey(date) === fullKey)
        : percent
          ? (snippet) => [...snippet.matchAll(PERCENT_IN_TEXT)].some(([number]) => percentKey(number) === percentKey(percent))
          : (snippet) => new RegExp(String.raw`\b${year}\b`).test(snippet);
      if (!labels.length || labels.some((label) => foundIn(snippets.get(label)))) continue;
      warnings.add(`${fullDate || year || `${percentKey(percent)}%`} does not appear in the cited excerpts (${labels.join(", ")}).`);
      if (warnings.size === 3) return [...warnings];
    }
  }
  return [...warnings];
}
