# Deployment

Two supported targets: **Render** (least work, managed Postgres and Redis) and **AWS EC2**
(one instance running Docker Compose behind Caddy for HTTPS). Both run the same image, in two
roles:

| Process | Command | Job | Needs |
|---|---|---|---|
| **web** | `uvicorn` (the image's default) | Validate the webhook signature, record the delivery, enqueue a job. Public. | Postgres, Redis, webhook secret |
| **worker** | `python -m app.workers.worker` | Run the reviews: GitHub, the LLM, posting. Private (no inbound port). | Postgres, Redis, **GitHub App private key**, **Groq API key** |

The split is also a security boundary: **the internet-facing process never holds the GitHub App
key or the LLM key.** Only give each service the variables listed for it below.

| Variable | web | worker | Notes |
|---|:-:|:-:|---|
| `GITHUB_APP_ID` | ✔ | ✔ | Not secret |
| `GITHUB_WEBHOOK_SECRET` | ✔ | ✔ | Same value as the App's "Webhook secret". `openssl rand -hex 32` |
| `DATABASE_URL` | ✔ | ✔ | Postgres; `postgres://` and `postgresql://` both work |
| `REDIS_URL` | ✔ | ✔ | |
| `GITHUB_PRIVATE_KEY` *or* `GITHUB_PRIVATE_KEY_PATH` | – | ✔ | The PEM text, or a path to the file. See [Private key](#private-key-handling) |
| `GROQ_API_KEY` | – | ✔ | The worker refuses to start without it |
| `ADMIN_TOKEN` | optional | – | Enables `/admin/*`. Unset = disabled. `openssl rand -hex 32` |
| `PROMPT_VERSION`, `LLM_MODEL`, … | – | ✔ | All optional; see `.env.example` |

## 1. Create the GitHub App (both targets)

You need the public URL first, so do this after step 2 of either target (or create the App now
and edit the webhook URL later).

GitHub → Settings → Developer settings → GitHub Apps → **New GitHub App**:

- **Webhook URL**: `https://<your-domain>/webhooks/github`
- **Webhook secret**: a long random value (this becomes `GITHUB_WEBHOOK_SECRET`)
- **Repository permissions**: Pull requests **Read & write** · Contents **Read-only** ·
  Metadata Read-only (automatic). Nothing else.
- **Subscribe to events**: **Pull request**
- **Where can this App be installed**: "Only on this account" unless you mean to publish it.
- After creating it: note the **App ID**, then **Generate a private key** (downloads a `.pem`).
- **Install App** on the repositories to review.
- In the App's **Advanced** tab, the webhook **Content type** must be `application/json`.

## 2a. Render

1. Push the repository to GitHub. In Render: **New → Blueprint**, select it. Render reads
   [`render.yaml`](../render.yaml) and proposes a web service, a background worker, a Postgres
   database and a private Key Value (Redis) instance.
2. When prompted, fill the secrets (`sync: false` ones): `GITHUB_APP_ID`,
   `GITHUB_WEBHOOK_SECRET` (web and worker), `GROQ_API_KEY` and `GITHUB_PRIVATE_KEY`
   (worker only), optionally `ADMIN_TOKEN` (web).
   For `GITHUB_PRIVATE_KEY`, open the `.pem` and paste its whole text, including the
   `-----BEGIN` and `-----END` lines. (Or use a Secret File named `github-app.pem` on the
   worker and set `GITHUB_PRIVATE_KEY_PATH=/etc/secrets/github-app.pem`.)
3. Wait for the first deploy. The web service runs `alembic upgrade head` on start.
4. Your webhook URL is `https://<reviewer-web>.onrender.com/webhooks/github`. Put it in the
   GitHub App (section 1).
5. Verify (section 4).

Notes:

- **Health check**: the blueprint uses `/health` (liveness). Use `/ready` for your own uptime
  monitor: it also checks Postgres and Redis.
- **Worker shutdown**: when a deploy replaces the worker, RQ finishes the running review before
  exiting. `maxShutdownDelaySeconds: 300` gives it up to five minutes; a review running longer
  is cut off, and its pull request is recovered as described under [Operations](#operations).
- **Free instances sleep.** A sleeping web service makes GitHub's first delivery slow or time
  out (GitHub waits 10 s). Use at least the Starter plan for the web service and the worker.
- The blueprint was written from Render's documented schema but **has not been applied by me**;
  if Render rejects a field name, the dashboard shows which. The structure (web + worker +
  Postgres + private Redis, secrets not in git) is what matters.

## 2b. AWS EC2

Sizing: a `t3.small` (2 GB) runs everything for light use. The worker holds a repository
archive in memory while a review runs (limit 40 MB), so avoid 1 GB instances.

1. **Launch** Ubuntu 24.04 with an **Elastic IP**. Security group: inbound **80 and 443 only**
   from anywhere. Do not open 22 to the world: use **SSM Session Manager** (attach the
   `AmazonSSMManagedInstanceCore` role) or restrict 22 to your own IP. Do not open 5432, 6379
   or 9100: the production compose file publishes none of them anyway.
2. **DNS**: an `A` record for your domain pointing at the Elastic IP. Caddy needs this to obtain
   a certificate.
3. **Install Docker**: `curl -fsSL https://get.docker.com | sudo sh && sudo usermod -aG docker $USER`
   (log out and in).
4. **Get the code**: `git clone <your repo> ai-pr-reviewer && cd ai-pr-reviewer`
5. **Secrets**:
   ```bash
   cp .env.production.example .env.production && chmod 600 .env.production
   $EDITOR .env.production          # domain, passwords, keys: every empty value must be filled
   mkdir -p secrets                 # then copy your downloaded .pem to secrets/github-app.pem
   sudo chown root:10001 secrets/github-app.pem && sudo chmod 440 secrets/github-app.pem
   ```
   `10001` is the container's non-root user: only root and the worker can read the key.
6. **Start**:
   ```bash
   docker compose -f deploy/ec2/docker-compose.prod.yml --env-file .env.production up -d --build
   docker compose -f deploy/ec2/docker-compose.prod.yml ps        # all "healthy" after ~1 min
   curl https://<your-domain>/ready
   ```
7. Put `https://<your-domain>/webhooks/github` into the GitHub App (section 1) and verify
   (section 4).

What the production compose file does for you: Caddy is the only service with published ports
and only proxies `/webhooks/github`, `/health` and `/ready` (everything else, including
`/admin`, answers 404); Postgres and Redis exist only on the private Docker network; Redis
persists its queue to disk; every container restarts on failure and rotates its logs; the
worker gets 5 minutes to finish a review on shutdown.

**Updating**: `git pull && docker compose -f deploy/ec2/docker-compose.prod.yml --env-file .env.production up -d --build`.
**Backups**: the data that matters is the Postgres volume. A nightly
`docker compose exec -T postgres pg_dump -U reviewer reviewer | gzip > backup.sql.gz` copied to
S3 is enough; the queue can be rebuilt by redelivering webhooks.

## Private key handling

The key lets whoever holds it act as your App on every repository where it is installed.

- **Never commit it.** `.gitignore` excludes `*.pem` and `secrets/`, `.dockerignore` keeps them
  out of the build context, and `python scripts/check_repo.py` (also a CI job) fails if a key or
  a `.env` file is committed.
- **Only the worker has it.** The web process never reads it (and starts fine without it).
- **File or text.** `GITHUB_PRIVATE_KEY_PATH` points at a file mounted read-only (Docker
  bind mount, Render Secret File). `GITHUB_PRIVATE_KEY` carries the PEM text for platforms with
  only environment variables; newlines can be real or written as `\n`. If both are set, the
  text wins.
- **It is checked at startup.** The worker exits with a clear message if the key is missing or
  is not a PEM private key, instead of failing on the first review.
- **It cannot reach the logs.** The key (and each line of it) is registered with the log
  scrubber at startup, in addition to pattern-based redaction of PEM blocks and tokens.
- **Rotating**: GitHub App settings → Generate a new private key → update the secret → restart
  the worker → delete the old key in GitHub. Do the same for the webhook secret (update GitHub
  and the env var together) and `GROQ_API_KEY` if a value may have been exposed.
- On AWS, a step better than a file on disk: keep the PEM in **SSM Parameter Store
  (SecureString)** or Secrets Manager, grant the instance role read access, and write it to
  `secrets/github-app.pem` from a deploy script (`aws ssm get-parameter --with-decryption`).

## 3. Health checks

| Check | What it tells you | Use it for |
|---|---|---|
| `GET /health` | The web process is up. Checks nothing else, on purpose. | Platform health check / restart decisions. A database outage must not restart a healthy web process in a loop. |
| `GET /ready` | Postgres **and** Redis answer within 3 s. `503` names which one is down (never why; the reason is in the log). | Uptime monitors, alerts. |
| `python -m app.workers.healthcheck` | This container's worker is registered (heartbeating) in Redis. Exit 0/1. | Docker `HEALTHCHECK` (already in the compose files). A worker has no HTTP port. |
| `worker:9100/metrics` | Prometheus counters from the worker. | Scrape on the private network only. Never expose it. |

Logs are JSON on stdout (`docker compose logs -f worker`, or Render's log view). Useful events:
`webhook_duplicate` / `webhook_ignored` (why a delivery did nothing), `diff_prepared`, `review_posted`,
`review_nothing_to_post`, `review_skipped`, `llm_call_failed`, `llm_output_invalid`,
`agent_limit_hit` and `enqueue_failed` (Redis was unreachable: GitHub will see a 5xx and can redeliver).

## 4. Verify a deployment

1. `curl https://<domain>/ready` → `{"status":"ready", ...}`.
2. GitHub App → **Advanced → Recent Deliveries** → redeliver the "ping" (or any event): the
   response should be `200`. `401` = the webhook secrets differ; `413` = body over
   `WEBHOOK_MAX_BODY_BYTES`.
3. Open a small PR on an installed repository. Within about a minute the worker logs
   `diff_prepared` and then `review_posted` (or `review_nothing_to_post` if it found nothing
   worth saying), and the PR shows a review from your App.
4. Check the worker is healthy: `docker compose ps` (EC2) or the Render worker's logs.

## Operations

- **A review failed or was lost**: `GET /admin/failed` lists failed jobs; `POST
  /admin/failed/<job_id>/requeue` retries one. The admin API needs `ADMIN_TOKEN`. On EC2 it is
  not proxied publicly, so call it from inside the container:
  ```bash
  docker compose -f deploy/ec2/docker-compose.prod.yml exec -T app python -c \
    "import os,urllib.request as u; r=u.Request('http://127.0.0.1:8000/admin/stats', headers={'X-Admin-Token': os.environ['ADMIN_TOKEN']}); print(u.urlopen(r).read().decode())"
  ```
- **A review stuck as "running"** (the worker was killed mid-review): after
  `REVIEW_STALE_MINUTES` (15) the next delivery for the same commit takes it over. Redelivering
  the webhook from GitHub's Recent Deliveries is the manual trigger.
- **Scaling**: more throughput = more workers (`docker compose up -d --scale worker=3`, or more
  Render worker instances). The web process rarely needs more than one.
- **Migrations**: the image runs `alembic upgrade head` before the web server starts. With
  several web replicas, run migrations as one separate release step instead, so two replicas do
  not race.
- **Costs**: `GET /admin/stats` reports cost and latency per prompt version, from what each
  review actually used.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| Deliveries show `401` | `GITHUB_WEBHOOK_SECRET` differs between GitHub and the web service |
| Deliveries show `200` but no review appears | Worker not running or unhealthy; check its logs. Or the PR action is not `opened`/`synchronize`/`reopened`. Or the commit was already reviewed |
| Worker exits at start: "GitHub App key problem" | Key missing, unreadable by uid 10001 (EC2: `chown root:10001`, `chmod 440`), or not a PEM |
| Worker exits at start: `GROQ_API_KEY is not set` | Add it to the **worker's** environment |
| `/ready` is `503` | The named dependency is unreachable from the web container |
| Caddy cannot get a certificate | DNS does not yet point at the instance, or ports 80/443 are blocked |
| Reviews time out | Raise `JOB_TIMEOUT_SECONDS` only together with the settings it must stay above (the app refuses an inconsistent combination at startup and says which) |
