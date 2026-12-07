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
