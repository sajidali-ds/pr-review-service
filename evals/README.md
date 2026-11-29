# Evaluation harness (phase 8)

Measures what the reviewer finds, what it gets wrong, and what it costs, on a folder of
labelled cases, without GitHub, a database or a queue. It runs the real pipeline (chunking,
single-pass or agent reviewer with the same tools, position mapping, noise control).

## Workflow

```bash
# 1. make cases (see "Dataset"); 16 sample cases are already in evals/cases/
python -m evals inject evals/sample_repo --count 20 --benign 6 --seed 1 --prefix mine
python -m evals list

# 2. what would a run cost? (no API calls; shows how much is already cached)
python -m evals run --prompt-versions v1 v2 v3 --model <dated-model-id> --dry-run

# 3. run every prompt version on every case; saves evals/results/*.json + a first report
export GROQ_API_KEY=...
python -m evals run --prompt-versions v1 v2 v3 --model <dated-model-id> --experiment baseline

# 4. label what was generated (blind to the prompt version), then rebuild the report
python -m evals label
python -m evals report --experiment baseline        # -> evals/reports/comparison.{md,csv}
```

Re-running step 3 is free: every chunk review is cached in `evals/.cache/`. Use `--no-cache`
to measure real run-to-run variance. `--concurrency 4` is faster but can inflate latency.
v1 has no tools section, so it is run single-pass; v2/v3 run as `--mode agent` (default).

## Dataset

```
evals/cases/<case-id>/
    labels.json     {"issues": [{id, file, start_line, end_line, category, severity, ...}]}
                    "issues": []  means a clean PR: nothing should be reported
    change.diff     the PR as a unified diff
    repo/           the whole repository at the head commit (surrounding code + agent tools).
                    Optional; without it the case is reviewed from the diff alone.
    base/           optional, instead of change.diff: repo before the change
    comment_labels.json   your manual labels (written by `evals label`)
```

Lines in labels.json are NEW-file line numbers. Two ways to add cases:

* `python -m evals inject <clean-python-repo>`: picks places where one small bug can be
  introduced (missing `await`, off-by-one, flipped comparison, `and`/`or` swap, removed guard
  clause, SQL built with an f-string, hard-coded secret, TLS verify off, swallowed exception,
  `/` -> `//`) and writes the case. The line range is read back from the diff, not guessed.
  `--benign N` also makes clean cases (docstring/comment only). Same `--seed` = same cases.
  Open a few `change.diff` files: a mutation can occasionally be harmless.
* `python -m evals new-case --id x --base DIR --head DIR --issue "app/x.py:10-12:bug:text"`
  for real or hand-made PRs (any language). Aim for real PRs plus 1/3 clean cases.

## Metrics: definition and limits

"Posted" = the comments that would actually be posted: after position mapping, confidence
threshold, dedupe and the per-review cap (the same code as production). Removed comments are
kept in the results, marked with the reason.

A comment **hits** an issue when it is on the same file and its line (the relocated line if
the mapper moved it) is inside the issue's range ±2 lines (`--line-tolerance`).

| Metric | Computed as | Limits |
|---|---|---|
| **Recall** | issues hit by ≥1 posted comment / all issues | Location-based: a comment on the right line about the wrong thing counts (optimistic); a right comment on the wrong line is missed (pessimistic). Injected bugs are small and local, easier than real ones. |
| Recall before noise control | same, using every comment the model produced | The gap to Recall is what the filters cost you. |
| **Verified recall** | issues hit by a posted comment you labelled *useful* / all issues | Needs labels; unlabelled hits do not count, so it is a lower bound until coverage is 100%. |
| **Useful-comment rate** | labelled *useful* / labelled posted comments | Only describes labelled comments. Check **Label coverage**. Your judgement is the ground truth, and you wrote the labels: label blind, ideally have a second person label a sample. |
| **False-positive rate** | labelled *wrong* / labelled posted comments | "Wrong" is your call: a real problem not in labels.json is *useful*, not wrong. |
| Noise rate | labelled *noise* / labelled | Technically true but not worth saying (nitpick, pre-existing). |
| Unmatched rate | posted comments hitting no known issue / posted | Needs no labels, but counts real problems missing from labels.json as false positives (pessimistic). |
| Clean PRs with ≥1 comment | clean cases with a posted comment / clean cases | The "does it stay quiet when it should" check; small n. |
| **Comments per PR** | posted comments / cases (and before noise control) | Mean only; depends on diff size. |
| **Cost per PR** | sum of call costs / cases, from the price book | Replayed from the cache: it is what the answer cost when it was made, not $0. `n/a` if a model has no price (never 0). "Spent by this run" is the real spend. |
| **Latency per PR** | LLM time = sum of API call times; wall = whole review incl. tools (mean, p50, p95) | Measured when the review ran live and replayed from the cache. With ~40 cases p95 is the 2nd slowest. Affected by API load, `--concurrency` and retries inside the SDK. |
| Intervals `[a–b]` | 95% Wilson interval of a proportion | Assume independent trials; issues in one PR are not. Treat as optimistic. With 16-40 cases a few points of difference is noise: look at *issues gained/lost* in the "Versus" table. |

Comparing runs: only cases completed by **every** run are used, so each run is scored on
the same PRs. Cases whose diff or repo changed after the run are flagged.

## Reproducibility

* Same inputs -> same answers: results are cached by (case content, chunk text, model,
  temperature, prompt fingerprint, review mode, agent limits). Edit a prompt and only that
  version is re-run.
* The prompt "nonce" is derived from the case, not random, so a chunk's prompt text is
  identical on every run (production keeps it random on purpose).
* Model: pass a **dated snapshot id**. Aliases are accepted but flagged: the provider can
  change what they point to. Each run records the ids the API reported (`models_reported`).
* `--temperature` is optional. The installed SDK has no `temperature` argument, so it is sent
  in the raw request body; if the API rejects it for your model the run stops with HTTP 400.
  Without it the API default applies and repeatability comes from the cache.
  Even at temperature 0 the API is not guaranteed bit-identical: cache = real reproducibility.
* Failed or limit-truncated chunks are never cached; re-run to retry only those.
* Differences from production, on purpose: tool-call rate limit lifted (it protects GitHub's
  quota), no shared job deadline, repository read from `repo/`.
