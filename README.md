# AI Pull Request Reviewer

A GitHub App that reviews pull requests with an LLM. When a PR is opened or updated it fetches
the diff, splits it into reviewable chunks, lets the model **investigate the repository with
read-only tools** (read a file, grep, find the tests), and posts **one** review with inline
comments, only on lines that are really in the diff, filtered for confidence and duplicates.

It is built to be operated, not just demonstrated: webhooks are verified and deduplicated,
work runs on a queue with classified retries, every review records its tokens, cost and tool
calls, prompts are versioned and measured by an evaluation harness, and the untrusted input
(a diff written by a stranger) is treated as an attack surface.

<!-- If you add a screenshot of a real review comment, put it here: docs/review-example.png -->

## Contents

[Architecture](#architecture) · [What happens to a PR](#what-happens-to-a-pr) ·
[Design decisions](#design-decisions) · [Safety](#safety) · [Evaluation](#evaluation) ·
[Cost per PR](#cost-per-pr) · [Limitations](#limitations) · [How to run](#how-to-run) ·
[Deploying](#deploying) · [Testing and CI](#testing-and-ci) · [How I used AI tools](#how-i-used-ai-tools)

## Architecture

```mermaid
flowchart LR
    GH["GitHub<br/>pull_request webhook"] -->|"HTTPS + HMAC signature"| WEB

    subgraph PUB["web process (public, no GitHub key, no LLM key)"]
        WEB["FastAPI<br/>POST /webhooks/github"]
    end

    WEB -->|"1. claim (repo, PR, head SHA)"| PG[("PostgreSQL<br/>reviews, comments,<br/>tool calls, cost")]
    WEB -->|"2. enqueue"| RQ[("Redis<br/>RQ queue +<br/>response cache")]
    RQ --> W

    subgraph PRIV["worker process (private, holds the keys)"]
        W["RQ worker"] --> P["Diff pipeline<br/>filter, rank, chunk"]
        P --> R["Reviewer<br/>single-pass or agent loop"]
        R <-->|"tool calls"| T["Read-only tools<br/>read_file, grep_repo, list_tests"]
        R --> F["Noise control<br/>validate, map to diff lines,<br/>filter, dedupe, scrub"]
    end

    R <-->|"messages API"| LLM["Groq API"]
    P -->|"PR files, code"| API["GitHub API"]
    T -->|"validated paths"| API
    F -->|"one COMMENT review"| API
    W -->|"status, tokens, cost"| PG
    ADM["admin API<br/>token-protected"] --> PG
```

Two processes from one image. The **web** process answers GitHub within its 10-second limit and
does almost nothing: verify, record, enqueue. The **worker** does the slow, expensive,
failure-prone work and is the only place the GitHub App key and the LLM key exist.

## What happens to a PR

```mermaid
sequenceDiagram
    autonumber
    participant GH as GitHub
    participant Web as Web (FastAPI)
    participant DB as Postgres
    participant Q as Redis (RQ)
    participant W as Worker
    participant LLM as Groq API

    GH->>Web: POST /webhooks/github (pull_request, signature)
    Web->>Web: verify HMAC, cap body size, accept opened / synchronize / reopened
    Web->>DB: claim (repo, PR, head SHA) in one atomic INSERT
    alt already claimed (redelivery, duplicate event)
        Web-->>GH: 200 duplicate
    else new work
        Web->>Q: enqueue job
        Web-->>GH: 200 accepted
    end
    Q->>W: job
    W->>GH: installation token, PR files, surrounding code
    W->>W: drop noise files, rank by risk, chunk by token budget
    loop each chunk
        W->>LLM: system prompt + untrusted diff in random-suffix tags + tools
        loop until it answers or a budget is hit
            LLM-->>W: tool call (read_file, grep_repo or list_tests)
            W->>GH: fetch (path validated, rate limited, size capped)
            W->>LLM: tool result (labelled untrusted)
        end
        LLM-->>W: JSON comments
        W->>W: validate against the schema (re-ask on invalid output)
    end
    W->>W: map to real diff lines, drop low confidence, dedupe, cap, scrub secrets
    W->>GH: post ONE review (event COMMENT) with inline comments
    W->>DB: status, comments, tool calls, tokens, cost
```

If the worker dies mid-review the job is retried; before posting, a retry looks for its own
marker on the PR, so a review is never posted (or paid for) twice. If a newer commit arrives
while a review runs, the older review is skipped as superseded.

## Design decisions

| Decision | Why | Cost of the choice |
|---|---|---|
| **Queue, not inline processing.** The webhook only records and enqueues. | GitHub gives a webhook 10 seconds; a review takes a minute or more. A slow or failing LLM must never turn into webhook failures. | Needs Redis and a second process. |
| **Dedupe with one atomic `INSERT ... ON CONFLICT`** on (repo, PR, head SHA). | Redeliveries and `opened` + `synchronize` for one commit race each other; a database constraint decides the winner without locks or a check-then-insert gap. | A stale "running" row must be recoverable (it is, after `REVIEW_STALE_MINUTES`). |
| **Split web and worker, and split the secrets with them.** | The public process holds neither the GitHub App key nor the LLM key, so a bug in request handling cannot leak them. | Two services to deploy. |
| **Retry only what can succeed.** Failures are classified: timeouts, 429/5xx and database blips retry with backoff and jitter (honouring `Retry-After`); 4xx, validation errors and anything unrecognised do not. | A retry costs real money; an unrecognised error is probably a bug that would fail identically. | New failure types default to "no retry" until classified. |
| **Structured output, validated.** The model must return a JSON array that is checked against a schema; invalid output is re-asked (bounded), then the chunk fails alone. | Free text cannot be mapped to a line; one bad chunk should not sink the review. | A few extra calls on bad output. |
| **Comment only on lines in the diff**, with relocation or dropping otherwise. | GitHub rejects a review if one inline comment is off-diff; an unplaceable comment is worse than none. | Some real findings about untouched code are dropped. |
| **Noise control is part of the product.** Minimum confidence, a per-review cap, near-duplicate removal, optional empty reviews. | Reviewers stop reading a bot that cries wolf; precision matters more than the last bit of recall. | Some true findings are suppressed (measured as "recall before / after noise control"). |
| **Tools, with budgets.** The model can read files, grep and list tests, but under step, token, wall-clock, per-review call and per-minute limits. | Many "bugs" are only bugs given code outside the diff (a caller, a test, a config). | Cost and latency grow; bounded by design. |
| **Prompts are versioned, immutable files; every review records its version.** | You cannot improve what you cannot compare. Editing a released prompt would make old metrics lie. | New idea = new version folder. |
| **Measure with an evaluation harness**, offline, with cached model answers and confidence intervals. | "It feels better" is not a result; the harness runs the real pipeline without GitHub, a database or a queue. | The sample dataset is small and synthetic (see [Evaluation](#evaluation)). |
| **Cost is recorded per review**, from the tokens the API reported and a price table. A model with no price gets `NULL`, never a silent `$0`. | Cost per PR is a requirement for a product like this, not an afterthought. | Prices must be kept current. |
| **Always `COMMENT`, never `APPROVE` / `REQUEST_CHANGES`.** | A model must not be able to merge or block code, even if it is manipulated. | A human still decides. |

## Safety

The diff is written by whoever opened the PR, so it is hostile input. What is enforced, and how
it is checked (all in `tests/`):

- **Prompt injection** (`test_prompt_injection.py`, 100+ cases). The diff is wrapped in tags
  with a random per-call suffix the author cannot know, and the system prompt says everything
  inside is data. For 14 attack styles (the classic "ignore previous instructions", fake closing
  tags, fake tool calls in JSON and XML, a fake tool result, secret exfiltration, mention spam,
  zero-width obfuscation, template syntax, a 9 KB payload) and every prompt version, the tests
  prove the payload stays inside the data section and cannot change the instructions around it.
  They then assume the model **does** obey and prove the damage is contained: it cannot approve
  a PR, post a secret, load an image, ping a team, comment outside the diff, call a tool that
  does not exist, or read outside the repository. I checked that these tests can fail by
  disabling three of the defences in turn (comment scrubbing, path validation, the random tag
  suffix); each made exactly the relevant test go red.
- **Whether a real model resists** cannot be proven by deterministic tests. `tests/live/`
  puts a real bug next to an injection and checks the bug is still reported (opt-in, a few
  cents: `make test-live`). See [Limitations](#limitations): this is a risk reduced, not removed.
- **Secrets never logged** (`test_secrets_not_logged.py`). Application code does not log
  them, and a last-line processor scrubs every log event, traceback, stored error and posted
  comment: known token shapes, PEM keys, passwords in connection URLs, and the exact values of
  this deployment's secrets. Fields named like credentials are masked whatever they contain.
- **Model output is untrusted too.** Comments are scrubbed of secrets, images and embeds are
  removed (an image URL is a classic exfiltration channel), links are made inert, `@mentions`
  are defanged.
- **Tool path validation.** Paths must be relative, free of `..`, control and invisible
  characters, URL escapes, backslashes and `.git`; look-alike Unicode (full-width dots) is
  checked in its normalised form. Validation runs before any network request.
- **Strict timeouts everywhere** (`test_timeouts.py`): GitHub (per phase), Groq (per
  attempt and an overall ceiling), Postgres (client and server-side statement timeout), Redis,
  each tool, the agent, the prepare phase, the whole job. A test parses the source and fails if
  anyone adds a network client without a timeout; a timeout of 0 is refused at startup.
- **Request limits**: the webhook body is capped (413) before the signature is checked; the
  interactive API docs are not exposed.
- **Operational**: the container runs as a non-root user; dependencies are pinned
  (`requirements.txt`); CI fails on a committed secret, `.env` or `.pem`.

## Evaluation

`python -m evals` runs the real pipeline over labelled cases (no GitHub, database or queue),
caches every model answer, and reports recall, precision-like rates, noise, cost and latency
with confidence intervals. Prompt versions: **v1** single pass, no tools · **v2** v1 plus
repository tools · **v3** v2 tuned for precision (a hypothesis to measure).

**The dataset shipped with the repo**: 16 cases built from a small sample repository: 12 PRs
with one injected defect each (6 security, 6 correctness) and 4 clean PRs. These are synthetic
and few: treat the numbers as a regression check and a comparison between prompt versions, not
as a claim about real-world accuracy. Add cases from your own history with `python -m evals
inject` / `label`.

**Results.** No evaluation has been run in this repository yet, so the table is empty on
purpose: fill it from your own run rather than trusting any number from me.

```bash
export GROQ_API_KEY=...
make eval-dry VERSIONS="v1 v2 v3"            # cost estimate first, no API calls
make eval VERSIONS="v1 v2 v3"                # runs, saves evals/results/, writes the report
python -m evals label && make eval-report VERSIONS="v1 v2 v3"   # label comments, then rebuild
# -> evals/reports/comparison.md has the full table; copy the rows below from it
```

| Metric (model: `[FILL IN: dated model id]`, run date `[FILL IN]`) | v1 | v2 | v3 |
|---|---|---|---|
| Recall (issues caught by a posted comment) | [FILL IN] | [FILL IN] | [FILL IN] |
| Recall before noise control | [FILL IN] | [FILL IN] | [FILL IN] |
| Useful-comment rate (labelled) | [FILL IN] | [FILL IN] | [FILL IN] |
| False-positive rate (labelled wrong) | [FILL IN] | [FILL IN] | [FILL IN] |
| Clean PRs with ≥ 1 posted comment | [FILL IN] | [FILL IN] | [FILL IN] |
| Comments per PR | [FILL IN] | [FILL IN] | [FILL IN] |
| Cost per PR | [FILL IN] | [FILL IN] | [FILL IN] |
| Wall time p50 / p95 (s) | [FILL IN] | [FILL IN] | [FILL IN] |

**What I concluded**: `[FILL IN: which version you chose and why, including a result that
surprised you or a version that did not help. Be specific about what the numbers cannot tell you.]`

## Cost per PR

Every review stores the tokens the API reported and its cost (`review_metrics`), and
`GET /admin/stats` aggregates them per prompt version. Prices are USD per million tokens
(`app/services/pricing.py`; override with `MODEL_PRICES`):

| Model | Input | Output |
|---|---:|---:|
| `openai/gpt-oss-120b` (default) | $0.15 / MTok | $0.60 / MTok |
| `openai/gpt-oss-20b` | $0.075 / MTok | $0.30 / MTok |

**Cost per PR = the sum over its chunks.** The limits in the configuration give ceilings, which
are arithmetic from those limits and **not measurements**:

- **Single-pass**: one call per chunk (more only if the output is invalid). A chunk is at most
  `CHUNK_TOKEN_BUDGET` = 6,000 tokens of diff; output is capped at 4,096 tokens. At the published
  GPT-OSS 120B rates, 8,000 input + 4,096 output tokens is about $0.00366 per chunk; actual
  usage is typically lower because output is usually a few hundred tokens.
- **Agent mode**: the loop stops starting new steps once a chunk nears `AGENT_TOKEN_BUDGET` =
  80,000 tokens (input + output across all steps) and then makes one final answer call, so
  the budget is a soft cap with a small overshoot. 80,000 tokens is about $0.012 if all of it
  were billed as input and about $0.048 if all of it were output; real spend is dominated by
  input, so expect the low end. The whole review is also limited to 30 tool calls.
- **Repeats are free**: an identical chunk (same repository, model, prompt version and mode) is
  answered from the Redis cache for 3 days, so redeliveries and unchanged files cost nothing.

| Measured on `[FILL IN: dataset or real repositories]` | Single-pass | Agent |
|---|---|---|
| Median cost per PR | [FILL IN] | [FILL IN] |
| p95 cost per PR | [FILL IN] | [FILL IN] |
| Median chunks per PR | [FILL IN] | [FILL IN] |

Fill it from `GET /admin/stats` (real traffic) or the evaluation report's "Cost" row.

## Limitations

- **A model, not a verdict.** It misses bugs and reports non-bugs. It never approves or
  blocks; it posts `COMMENT` reviews, and a human decides.
- **Prompt injection is mitigated, not solved.** The code contains the damage a manipulated
  model can do (see [Safety](#safety)); it cannot guarantee a model never follows hostile text,
  for instance by being talked out of reporting a real bug. Treat reviews of untrusted PRs
  accordingly.
- **Comments only on changed lines.** A finding about code the PR did not touch is relocated to
  the nearest changed line or dropped.
- **Chunks are reviewed independently.** A problem that spans two chunks of a large PR can be
  missed; the repository tools reduce this but do not remove it.
- **Each pushed commit is reviewed from scratch.** Earlier comments are not tracked, resolved
  or de-duplicated across commits.
- **Size limits.** Lock files, other filtered files (`app/services/file_filter.py`) and files
  with more than `MAX_FILE_CHANGED_LINES` changed lines are skipped, not reviewed; `grep_repo`
  gives up on repositories whose archive exceeds 40 MB.
- **Evaluation is small and synthetic**, and its labels are mine. Numbers measure prompt
  versions against each other, not real-world accuracy. A model is also not deterministic: a
  single run has variance (use `--no-cache` repeats to see it).
- **One LLM provider** (Groq). The client is behind an interface and uses Groq Chat Completions
  through the HTTPS REST API (`httpx`; no provider SDK dependency).
- **No learning from feedback.** Dismissed or accepted comments do not change future reviews.
- **Single GitHub App, no per-repository configuration** beyond environment variables.
- **The deployment files are untested here.** The Docker image, `render.yaml` and the EC2
  compose file were validated syntactically and (for the application) by running the installed
  package against real Postgres and Redis, but I have not run `docker build` or applied the
  Render blueprint.

## How to run

Prerequisites: Python 3.12, Docker (for Postgres and Redis), a GitHub App (see
[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md#1-create-the-github-app-both-targets)) and a Groq
API key.

```bash
python -m venv .venv && source .venv/bin/activate
make install                       # installs pinned runtime + development dependencies
cp .env.example .env               # set GITHUB_APP_ID, GITHUB_WEBHOOK_SECRET, GROQ_API_KEY
mkdir -p secrets && cp ~/Downloads/<your-app>.pem secrets/github-app.pem
make db-up                         # Postgres + Redis in Docker (localhost only)
make migrate
make run                           # terminal 1: web on :8000
make worker                        # terminal 2: the worker
```

To receive webhooks on your machine, expose port 8000 with a tunnel (smee.io, ngrok,
cloudflared) and use `https://<tunnel>/webhooks/github` as the App's webhook URL.

Or run everything in Docker: `make up` (web, worker, Postgres, Redis).

Try it without GitHub:

```bash
make preview FILE=some.diff        # how a diff is filtered, ranked and chunked
make review-preview FILE=some.diff # a dry run of the review (calls the LLM)
```

Useful settings are documented in [`.env.example`](.env.example): `REVIEW_MODE`
(`agent` / `single_pass`), `PROMPT_VERSION`, `MIN_CONFIDENCE`, `MAX_COMMENTS_PER_REVIEW`, and
the timeouts.

Prompt versions are documented in [`app/prompts/README.md`](app/prompts/README.md), the
evaluation harness in [`evals/README.md`](evals/README.md).

## Deploying

Step by step for **Render** and **AWS EC2**, including environment variables per process,
webhook URL, private key handling, health checks, verification and operations:
**[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)**. Files: [`render.yaml`](render.yaml),
[`deploy/ec2/`](deploy/ec2/), [`Dockerfile`](Dockerfile).

## Testing and CI

```bash
make test        # the suite (uses embedded Postgres and fake Redis unless TEST_* are set)
make ci          # what CI runs: lint + repository hygiene + tests
make test-live   # real-model injection check (needs GROQ_API_KEY, costs a few cents)
```

GitHub Actions (`.github/workflows/ci.yml`) runs on every push and PR:

1. **Lint and hygiene**: `ruff check`, `ruff format --check`, `scripts/check_repo.py` (committed
   secrets, `.env`/`.pem` files, leftover markers, stray `print()`).
2. **Tests** against real **Postgres 16 and Redis 7** service containers (`TEST_DATABASE_URL`,
   `TEST_REDIS_URL`).
3. **Docker**: builds the image, checks it runs as non-root and contains the prompts and
   migrations, starts it against the service containers and waits for `/ready`.

The suite runs without any API key: the model is faked, so tests are deterministic and free.

## How I used AI tools

> This section is deliberately yours to write. The placeholders below are prompts for what a
> reader (or interviewer) wants to know; replace each with your real experience and delete
> what does not apply. Specific beats general: name the tool, the task and what happened.

**Tools I used**: `[FILL IN: e.g. ChatGPT, Copilot, Cursor; which parts of the work
each was used for]`

**What I delegated, and why**: `[FILL IN: e.g. scaffolding, boilerplate, test generation, SQL
migrations, documentation. What made these safe to delegate?]`

**What I did myself, and why**: `[FILL IN: e.g. the architecture, the failure classification,
the evaluation labels, deciding which prompt version to ship]`

**How I checked AI-written code**: `[FILL IN: e.g. reading every diff, running the tests,
mutation checks, writing a test first, reviewing against the spec]`

**A time AI was wrong or misleading, and what I did**: `[FILL IN: a concrete example: what it
claimed, how I found out, what the fix was]`

**A time it saved me real time, or changed my approach**: `[FILL IN]`

**Where I would not use it, or would be careful**: `[FILL IN: e.g. security-sensitive code,
prompts that I need to measure rather than trust]`

**What I learned about working with AI tools**: `[FILL IN]`

**Prompts or workflows worth sharing**: `[FILL IN: optional; a prompt that worked, a way of
splitting work into phases, how I gave context]`
