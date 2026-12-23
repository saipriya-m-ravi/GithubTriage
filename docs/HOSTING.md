# Hosting GithubTriage — how it would work (not deployed)

**Decision (2026-12-23): not hosted.** GithubTriage is a tool a maintainer runs
for their own repositories. Real users self-host it (their own GitHub App,
keys and LLM budget) with the Docker image and `docker compose --profile app
up -d`. That is what the README covers and it is tested live. A public copy would only
serve the portfolio, and with a $0 budget it costs more than it adds: cold
starts, the shared Groq free quota, a public endpoint to watch. The live flow
is shown with a screen recording instead.

This page records **how it would be hosted**, in two variants, so the work
can be picked up later without redoing the research.

> **Prices and limits are as of 2026-12-23**, mostly from third-party
> summaries that disagreed with each other in places. Check each provider's
> official pricing page before creating anything. Measured numbers (memory,
> database size) are from this repository's own image and database.

---

## 1. The pieces

| Piece | What it does | Needs |
|---|---|---|
| **Web service** (`uvicorn … create_app`) | `/healthz`, `/readyz`, `/demo`, `/webhook`, the approval page | Always on **only if** it receives webhooks |
| **Worker** (`githubtriage-worker`) | Takes webhook jobs from the queue, runs the graph | Always on (asks the database for work every 2 s) |
| **Postgres + pgvector** | Job queue, paused runs, demo budget, kill switch, issue + docs index | Reachable from both |
| **Groq** | The LLM calls | An API key; the free tier is ~200k tokens/day |
| **GitHub App** | Identity for webhooks, posting, maintainer login | Webhook + callback URLs pointing at the service |
| **Reproduction sandbox** (R4) | Runs snippets in Docker containers | **Never hosted.** Starting containers needs the host's Docker socket, which is root on the host |

**Measured (2026-12-23):**
- The web service uses 82 MB when idle.
- A process that embeds text (the worker) peaks at about 300 MB.
- The whole local database is 46 MB: issues 18 MB, embeddings 14 MB, docs 5 MB.

---

## 2. Variant A — demo page only ($0)

**What visitors get:** they open `https://<name>.onrender.com/demo`, paste an
issue, and see the real classification, completeness check and draft.
**Nothing is stored and nothing is posted.** It does **not** listen to any
GitHub repository: no webhooks, no worker, no approval page.

```
visitor ─► Render (free web service: the same Docker image) ─► Groq (separate free account)
                     │
                     └─► Neon (free Postgres): demo_usage (daily budget), service_flags (kill switch)
```

The demo turns off the duplicate finder and docs answers (no indexed project
sits behind a pasted issue). That means the database holds only two tiny
tables, the embedding model never loads, and no data has to be copied.

### Where and why

| Piece | Host | Why this one |
|---|---|---|
| Web service | **Render, free web service** (built from the repo's `Dockerfile`) | Free; builds Docker images from a GitHub repo; HTTPS included |
| Database | **Neon, free plan** | Free; sleeps when idle. That works here because nothing polls it: only demo visits query it |
| LLM | **A separate Groq account** (free) | The demo must not use up the daily tokens the evals need |

### Billing

| Item | Cost | Limits that matter |
|---|---|---|
| Render free web service | $0 | 750 free instance-hours a month. Sleeps after 15 min with no traffic, and the **first visit after that waits about a minute**. Free instances are for web services only |
| Neon free | $0 | 1 GB storage, 100 compute-hours a month, about 5 GB transfer. Sleeps after 5 min idle and wakes on the next query |
| Groq free | $0 | About 200k tokens/day. A demo run is 1–2 LLM calls, about 1.5–3k tokens (estimate). So **`DEMO_DAILY_RUNS` ≈ 40**, not the default 100 |
| **Total** | **$0** | The demo's own limits stay on: input size, 5 runs/hour per visitor, 2 at once, the daily budget |

### Steps

1. **Code changes first** (§4): items 1 and 2.
2. **Groq:** create a second account and API key for the demo.
3. **Neon:** create a project in a region close to Render's. Copy its connection
   string; it needs `sslmode=require`. Apply the migrations once from your machine,
   with `DATABASE_URL` set only for that one command:
   `uv run python -c "from githubtriage import db; print(db.migrate())"`.
4. **Render:** New → Web Service → this repository → Docker runtime → Free
   instance → health check path `/healthz`. Environment variables:
   - **Set:** `GROQ_API_KEY` (the demo key), `GROQ_MODEL`, `DATABASE_URL` (Neon),
     `DEMO_ENABLED=true`, `DEMO_DAILY_RUNS=40`, `LOG_FORMAT=json`,
     `PUBLIC_URL=https://<name>.onrender.com`.
   - **Leave unset:** `GITHUB_WEBHOOK_SECRET`, all `GITHUB_APP_*`,
     `SESSION_SECRET`. Without them `/webhook` refuses every delivery and login
     stays off. The code fails closed, so nothing else has to be switched off.
5. **Check it:**
   - `/healthz` answers 200, and `/readyz` reports the database as ok.
   - A demo run works.
   - The 6th run in an hour is refused.
   - `/webhook` refuses a delivery.
   - **A forged `X-Forwarded-For` does not reset the per-visitor limit** (§4 item 2).
6. **Operate:**
   - **Pause:** run `githubtriage pause` from your machine with `DATABASE_URL`
     pointing at Neon (the kill switch is a database flag).
   - **Logs:** in Render's dashboard.

---

## 3. Variant B — the full service (~$10–15 a month, estimate)

**What it adds:**
- When an issue is opened on an allowlisted repository, GitHub sends a webhook.
- The worker drafts a reply.
- A maintainer logs in with GitHub and approves.
- The bot posts the reply.

That is the flow that runs on your machine today with the smee relay.

```
GitHub ─(signed webhook)─► web service ─► Postgres job queue ─► worker ─► Groq
                               ▲                                   │
maintainer ─(GitHub login)─► approval page ◄─── draft (Postgres checkpoints)
                               │
                               └─► approve ─► bot comment on the issue
```

### Why it can't be free

- **The worker and the webhook endpoint must stay awake.** GitHub waits about
  10 s for an answer. A free service needs about a minute to wake, so the
  delivery fails, and GitHub does not retry it (`githubtriage redeliver` exists
  for exactly this).
- **The worker keeps a database that sleeps when idle awake.** It asks "any
  job?" every 2 s ([worker.py](../src/githubtriage/worker.py)
  `POLL_SECONDS`), so Neon's free plan never sleeps. If the smallest compute
  size is 0.25 units (not verified), an always-awake database uses about 182
  compute-hours a month against a free allowance of 100, so it would stop
  around mid-month. The database has to be one that may stay on.

### Where — the recommended stack: Railway, all in one project

| Piece | On Railway | Notes |
|---|---|---|
| Web service | Service built from the repository's `Dockerfile` | Public domain with HTTPS |
| Worker | Second service, same image, start command `githubtriage-worker` | No public port |
| Postgres + pgvector | The pgvector Postgres template | Run `CREATE EXTENSION vector` (migration 0001 does it) |
| Migrations | A pre-deploy command running `db.migrate()` | Like compose's `migrate` step |

### Billing (Railway, estimate)

| Item | Estimate |
|---|---|
| Hobby plan | $5/month minimum, which **counts as usage credit** (spend $3 → pay $5; spend $8 → pay $8) |
| Usage rates | About $10 per GB of RAM per month and $20 per vCPU per month, billed by the second, plus about $0.15/GB-month for storage and about $0.05/GB transfer |
| This app | Web ~0.15 GB + worker ~0.4 GB + Postgres ~0.2 GB ≈ 0.75 GB RAM ≈ $7.50, plus a little CPU and storage → **about $8–15/month** |
| Groq | Free tier is enough for a sandbox repository (each triage is 3–4 calls) |

### Alternatives considered

| Stack | Estimate | Trade-off |
|---|---|---|
| **Fly.io** | Web 512 MB ≈ $3.69 + worker 1 GB ≈ $6.70 a month, plus a database | Cheapest compute; the database has to live elsewhere (not Neon free, see above). Fly's own Managed Postgres costs more |
| **Render** | $7 web + $7 worker (no free background workers) + a paid Postgres | Simple, but the most expensive of the three |

### Steps

1. **Code changes first** (§4): all four items.
2. **Railway:** create the project (Postgres + web + worker) and set the
   pre-deploy migration command.
3. **Environment variables** (both services):
   - **App and keys:** `GROQ_*`, `DATABASE_URL` (Railway's reference to the
     database), `GITHUB_WEBHOOK_SECRET`, `GITHUB_APP_ID`, the App's private key
     (§4 item 3), `GITHUB_APP_CLIENT_ID`/`_SECRET`, `SESSION_SECRET`.
   - **Behaviour:** `CHECKPOINTER=postgres`, `POST_MODE=github`,
     `POST_ALLOWED_REPOS=<only your repos>`, `REPRO_ENABLED=false`,
     `PUBLIC_URL=https://<domain>`, `LOG_FORMAT=json`.
4. **Copy the index** (the duplicate finder and docs answers need it). Copy only
   the index tables, never your local runs or jobs:
   `pg_dump --data-only -t issues -t issue_embeddings -t doc_chunks <local> | psql <railway>`.
   That's about 37 MB; no re-embedding needed.
5. **GitHub App settings:**
   - Webhook URL → `https://<domain>/webhook`.
   - Callback URL → `https://<domain>/auth/callback`.
   - Stop the smee relay.
6. **Check it:**
   - `/readyz` reports ok, and the worker log shows the bot login.
   - Open a sandbox issue → draft on the page → approve → bot comment.
   - `githubtriage status` shows latency, and `pause`/`resume` work.
7. **Spending:** set a usage limit or alert in Railway if offered. The kill
   switch stops all LLM work immediately.

---

## 4. Code changes either variant needs first

| # | Change | Why | Variant |
|---|---|---|---|
| 1 | **Listen on `$PORT`** (`--port ${PORT:-8000}`) | Hosts choose the port (Render's default is 10000); the image currently fixes 8000 | A, B |
| 2 | **Client IP only from the host's proxy** (`--proxy-headers` plus the right trusted address) | Behind a proxy every visitor looks like the proxy, so the per-visitor demo limit becomes one shared limit. Trusting `X-Forwarded-For` from anyone (`*`) is worse: uvicorn then takes a value the visitor can forge. Use the platform's documented client-IP header, and test with a forged header | A, B |
| 3 | **The App's private key from an environment variable** (e.g. `GITHUB_APP_PRIVATE_KEY`), besides the file path | Many hosts offer only environment secrets, no secret files | B |
| 4 | **Migrations as a pre-deploy step** on the host (the compose `migrate` service already does this) | Never start against an old schema | A (once, by hand), B |

---

## 5. What stays the same

- The **same Docker image** in every variant: no secrets inside, the model baked in,
  and it never downloads anything at run time (slice 7 module 10).
- **Fail closed:** a missing secret switches its feature off instead of
  opening it.
- The **kill switch**, the demo's limits, and posting only to
  `POST_ALLOWED_REPOS`.
