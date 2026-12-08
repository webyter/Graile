# Graile offline chat check

December 7, 2026. The same local Qwen2.5-Coder-7B-Instruct Q4_K_M weights and
loopback API were used before and after, with Web disabled, Chat Tools on,
temperature 0, top-k 1, seed 42, and a 64-token reply cap. Each prompt ran once
per build. The answer key was never sent to Graile. Score with
`python checks/live_quality.py` against the running server.

| Task | Before | After |
|---|---:|---:|
| Percentage of a number | Pass | Pass |
| Compound arithmetic | Pass | Pass |
| Two calculations | Pass | Pass |
| Categorical entailment | Fail | Pass |
| Raw JSON object | Fail (fenced) | Pass |
| Python code reading | Pass | Pass |
| SQL counts with NULLs | Fail | Fail |
| Meeting-time follow-up | Fail | Fail |
| Missing information | Pass | Pass |
| Leap-year calendar offset | Fail | Pass |
| **Total** | **5/10** | **8/10** |

Arithmetic answers were compared numerically; comma-separated results permit
whitespace differences. The raw JSON task must parse directly without fences.
The SQL answer was independently verified using an in-memory SQLite table.
Graile still returned 3, 2, 3 instead of 2, 1, 3, and 15:15 instead of 15:05
in the meeting example. These failures remain open.

This is a small task suite, not a general intelligence benchmark. Three cases
were corrected after seeing their failures, so the primary retest shows
regression coverage, not a held-out improvement estimate. No weights changed
and no paid model API was used. 84 backend tests and 23 frontend tests passed.

Four new wording/value variants (two logic, one percent, one calendar) passed
in the candidate. Run them with `python checks/live_quality.py --fresh`.
The variants exercise the same bounded helpers; the baseline was not run on
these four, and they do not show improvement outside those task families.

## Second retest: SQL and conversation time arithmetic

The same 10 prompts passed **10/10**, after 5/10 initially and 8/10 in the
first retest above. The two repaired cases now returned **2, 1, 3** for SQL
counts and **15:05, LARCH** for the meeting shift. This is a regression score
on seen tasks, not a claim about general reasoning.

Two additional versions tested before and after this change went from 1/2
to 2/2: counting NULL, duplicate zero, and an empty string; and carrying a
meeting into March from February 29 at midnight UTC without losing its code.
Run with `python checks/live_quality.py --transfer`. An ambiguity regression
also checks that the helper asks which meeting was meant rather than guessing.
The helper evaluates a bounded literal list; it does not run user-provided
SQL or schedule meetings. The local model weights did not change. All 90
backend and 23 frontend automated tests passed. Live web search and citation
behavior were checked separately in earlier batches and are not part of the
offline score.

## Live public facts: 7 December 2026

Five prompts were graded against primary publications. A pass required the
correct figure and period plus an actual source card whose excerpt supports
the answer. A bare citation marker did not count.

| Prompt | Starting build | Candidate |
| --- | --- | --- |
| UK annual CPI, October 2026 | Fail | 3.6%, [October ONS bulletin](https://www.ons.gov.uk/economy/inflationandpriceindices/bulletins/consumerpriceinflation/october2026) |
| Latest UK annual CPI | Fail | 3.6% in October 2026, same dated bulletin |
| UK annual CPI, September 2026 | Fail | 3.5%, [September ONS bulletin](https://www.ons.gov.uk/economy/inflationandpriceindices/bulletins/consumerpriceinflation/september2026) |
| Ghana real GDP, Q2 2026 | Fail | Still asks for a source |
| Fed funds target range, 28 October 2026 | Fail | Still asks for clarification |
| **Total** | **0/5** | **3/5** |

A separate wording with a different period (August 2026, no citation request)
returned 3.1% with the [August ONS bulletin](https://www.ons.gov.uk/economy/inflationandpriceindices/bulletins/consumerpriceinflation/august2026);
it was not run on the baseline. The four final ONS replies took 1.65–2.47
seconds on the test machine and generated no model tokens. The source parser
does not reuse the model's guess and refuses to guess if the page or period
cannot be verified. This measures one data lookup improvement, not live-news
accuracy in general. No model weights changed.

Reproduce via `python checks/live_public_facts.py` against the loopback server
with Web enabled. The question about the latest release will naturally
change when a new ONS bulletin is published. At this checkpoint, 94 Python
and 23 JS tests passed.

### Dated FOMC statements

The same five-prompt retest improved from **3/5 to 4/5**. Graile now
returns the published **3.75%–4.00%** target range for
[October 28, 2026](https://www.federalreserve.gov/newsevents/pressreleases/monetary20261028a.htm).
The three ONS cases remained correct. The Q2 Ghana GDP case still asks for a
source; the GSS production table checked via API ends at Q1 2026 even though
the GSS Q2 highlights have been published.

Two additional dated statements passed (candidate only):
[July 29, 2026](https://www.federalreserve.gov/newsevents/pressreleases/monetary20260729a.htm)
kept the range at 3.50%–3.75%, and
[September 16, 2026](https://www.federalreserve.gov/newsevents/pressreleases/monetary20260916a.htm)
raised it to 3.75%–4.00%. Graile verified the statement date and action, then
converted fractional rates into decimals. It did not use reserve-interest
rates or substitute a separate release when a specific date was unavailable.
The three final dated Fed calls each took 3.19–3.29 seconds and generated
no model tokens. All 97 Python and 23 JavaScript tests passed.

### Ghana quarterly real GDP

The original five-question live public-fact retest is now **5/5** (starting
build **0/5**). The [Bank of Ghana November summary, Real Sector Indicators
page](https://www.bog.gov.gh/wp-content/uploads/2026/11/Summary-of-Economic-and-Financial-Data-November-2026-1.pdf#page=4)
gave 6.0% year-over-year real GDP growth for Q2 2026. The dated UK CPI and
Fed controls still passed. An additional Q1 prompt returned 6.4% from the
same official table; a separate Q3 prompt correctly said the report did
not verify that quarter rather than borrowing another column. These two
extra prompts were not run on the baseline.

The answer checks the real year-on-year overall GDP row (including oil)
and aligns it with the requested quarter-end month. It does not use
quarter-on-quarter, annual-year, non-oil, or nominal figures. The route
reads one allowlisted report and cannot infer a figure not in that report.
The Ghana calls took 12.56–13.82 seconds in this run and generated no model
tokens. All 100 Python and 23 JavaScript tests passed. This is a narrow retest
on known question families, not a general measure of current-news accuracy.
