import test from "node:test";
import assert from "node:assert/strict";
import { citationWarnings } from "../web/citation-check.js";

const evidence = [
  {label: "W1", url: "https://example.com/a", title: "News from 2027", snippet: "A demo is planned."},
  {label: "W2", url: "https://example.com/b", title: "Schedule", snippet: "The test is planned for 2027."},
  {label: "W3", url: "javascript:alert(1)", title: "Schedule", snippet: "The test is planned for 2027."},
];

test("checks the cited excerpt and does not infer the contradicted year", () => {
  assert.deepEqual(citationWarnings("Scheduled for 2027, not 2026 [W1].", evidence),
    ["2027 does not appear in the cited excerpts (W1)."]);
  assert.deepEqual(citationWarnings("It will not be in 2026 [W1].", evidence), []);
  assert.deepEqual(citationWarnings("Test in **2027** [W2].", evidence), []);
});

test("requires a year in the cited group, not just any returned source", () => {
  assert.deepEqual(citationWarnings("In 2027 [W1, W2].", evidence), []);
  assert.deepEqual(citationWarnings("In 2027 [W1] [W2].", evidence), []);
  assert.deepEqual(citationWarnings("In 2027 [W1, W3].", evidence),
    ["2027 does not appear in the cited excerpts (W1)."]);
});

test("ignores code, uncertain formats, and already unmapped references", () => {
  const message = "```txt\nIn 2027 [W1].\n```\n\n`In 2027 [W1]`\n    In 2027 [W1].\n"
    + "In 2027 or 2028 [W1].\nIn 2027 [W5].";
  assert.deepEqual(citationWarnings(message, evidence), []);
  assert.deepEqual(citationWarnings("In 2027 [W1]."), []);
});

const dated = [
  {label: "W1", url: "https://example.com/a", title: "April 10, 2026",
   snippet: "The mission returned on April 11, 2026."},
  {label: "W2", url: "https://example.com/b", title: "Mission report",
   snippet: "The mission returned on 10 Apr. 2026."},
];

test("full-date claims require the same day, month and year in a cited excerpt", () => {
  assert.deepEqual(citationWarnings("It returned on **April 10, 2026** [W1].", dated),
    ["April 10, 2026 does not appear in the cited excerpts (W1)."]);
  assert.deepEqual(citationWarnings("It returned on April 10, 2026 [W1, W2].", dated), []);
  assert.deepEqual(citationWarnings("It returned on 2026-04-10 [W2].", dated), []);
  assert.deepEqual(citationWarnings("It did not return on April 10, 2026 [W1].", dated), []);
  assert.deepEqual(citationWarnings("Either on April 10 or April 11, 2026 [W1].", dated), []);
  assert.deepEqual(citationWarnings("It returned on February 30, 2026 [W1].", dated), []);
  assert.deepEqual(citationWarnings("It returned on 10th April 2026 [W2].", dated), []);
});

const rates = [
  {label: "W1", url: "https://example.com/a", title: "5.5%", snippet: "Inflation fell to 5.40 per cent."},
  {label: "W2", url: "https://example.com/b", title: "Comparison", snippet: "Inflation was 5.5 percent earlier."},
  {label: "W4", url: "https://example.com/c", title: "Earlier release", snippet: "Inflation was −0.20 percent."},
];

test("compares exact cited rates across ordinary percentage formats", () => {
  assert.deepEqual(citationWarnings("Ghana's inflation rate was **5.5%** [W1].", rates),
    ["5.5% does not appear in the cited excerpts (W1)."]);
  assert.deepEqual(citationWarnings("Ghana's inflation fell from 5.50% to 5.4% [W1].", rates), []);
  assert.deepEqual(citationWarnings("Inflation was 5.5% [W1, W2].", rates), []);
  assert.deepEqual(citationWarnings("Ghana's inflation was -0.2 percent [W4].", rates), []);
  assert.deepEqual(citationWarnings("The inflation rate was 0.2% [W4].", rates),
    ["0.2% does not appear in the cited excerpts (W4)."]);
  assert.deepEqual(citationWarnings("The inflation rate was 0.04% [W1].", rates),
    ["0.04% does not appear in the cited excerpts (W1)."]);
});

test("does not treat approximations, ranges or calculations as exact quoted rates", () => {
  for (const message of [
    "Inflation was about 6% [W1].",
    "The inflation rate was 5% or 6% [W1].",
    "The inflation rate stayed between 5% and 6% [W1].",
    "Inflation is expected to be 5%-6% [W1].",
    "Inflation climbed by 0.2 percentage points [W1].",
    "The rate difference was 1% [W1].",
    "Inflation was not 6% [W1].",
    "Inflation was 5,4% [W1].",
    "This example returns 6% [W1].",
  ]) assert.deepEqual(citationWarnings(message, rates), [], message);
});
