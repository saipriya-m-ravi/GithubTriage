## The project: **GITHUB-TRIAGE** — an agentic GitHub issue triage assistant

A GitHub App that watches a repository. When a new issue is opened, a LangGraph workflow (with one sandboxed agent for reproduction):
1. **Classifies** it (bug / feature / question / docs) and suggests labels and priority
2. **Finds duplicates** by searching past issues and docs (RAG)
3. **Checks completeness** — is there a version, repro steps, logs? If not, drafts a polite "please add X" request
4. **Attempts reproduction** for bugs with a code snippet, inside a sandbox
5. **Drafts a first response** grounded in docs and past issues, with citations
6. **Waits for a maintainer to approve** (human-in-the-loop) before posting anything

**Five-minute version:** [docs/CASE_STUDY.md](docs/CASE_STUDY.md), covering the problem, the design decisions, the measured results and what the failures taught.

### Status
Built in 8 vertical slices, each adding one capability to a system that already runs end to end.

- ✅ **Slice 1:** classify an issue (one structured LLM call with prompt-injection guardrails) → template-based draft reply → CLI.
- ✅ **Slice 2:** completeness check for bugs (conditional routing) → "please add…" requests from fixed, allowlisted wording.
- ✅ **Slice 3:** human approval — the run pauses, survives restarts (SQLite checkpoints), and resumes on approve / edit / reject; posting is idempotent per run (tested through a simulated crash). Replies go to a local outbox until the GitHub API arrives in slice 4.
- ✅ **Slice 4:** live GitHub issues — triage by `owner/repo#N` or URL, real comments posted only to allowlisted repos (exactly once per run, author-verified marker), and stale drafts discarded if the issue was edited or commented on after triage. Tested against fake and **recorded, anonymised** GitHub responses. **First real evaluation**: 237 closed pydantic issues with a maintainer-based answer key, a frozen dev/test split, and a cached, rate-limit-aware eval runner — see [Results](#results-so-far): **62.5% on the held-out test split (88.9% on issues kept as filed) vs 44.2% for trusting the reporter's form.** R3 measured against 50 hand-labelled reports.
- ✅ **Slice 5:** duplicate finder — past issues indexed in Postgres + pgvector with local embeddings; Stage 1 retrieves the 5 nearest *earlier* issues, Stage 2 (one LLM call) judges "same root cause?". Runs **in parallel** with classification. **Measured:** the true duplicate is in the top 5 for 67.3% of test pairs; Stage 2 **failed** its pre-registered precision bar on dev, so its answer is shown to the maintainer only, labelled as an unverified suggestion — the public reply never claims "duplicate".
- ✅ **Slice 6:** grounded answers for questions. Docs ingested with every anchor checked live, then searched in pgvector. The answer is made of points, and each point cites a source number plus a verbatim quote that code checks. An LLM judge from a different model family scores each point and was validated against hand labels (90% agreement). **Measured:** only 46.2% of points on test are fully supported by their source (bar 80%), so the maintainer sees the closest docs sections, not the answer text. The public reply is unchanged.
- ✅ **Slice 7:** a real service. GitHub sends a **signed webhook** → a durable **Postgres job queue** (each delivery accepted once; bots ignored) → a **worker** triages with the project's own **GitHub App** identity → a maintainer reviews on a **web page after logging in with GitHub** (role checked on every action) → the reply is posted **by the bot**. Plus a read-only **public demo** with abuse limits, a **kill switch**, redelivery of lost webhooks, redacted one-line-per-event logs, and model/prompt versions saved with every draft. **Live end to end** on a sandbox repo. Ships as **one Docker image** (pinned bases, non-root, no secrets inside, the embedding model baked in, offline at run time) with a compose setup for self-hosting. Not hosted publicly, by choice: [how it would be](docs/HOSTING.md).
- ✅ **Slice 8:** a **reproduction agent**, the one real agent in the system: our own ReAct loop that writes and runs scripts in a locked-down Docker sandbox (no network, read-only, no capabilities, resource limits; 10 escape attempts stopped). Code checks every claim against the recorded run, so the model's word is never trusted. **Measured:** the agent was **never wrong** on dev (12 of 12, against 6 wrong verdicts for running the snippet as written), but it answered only 71% of issues against the baseline's 94%. That fails a criterion fixed in advance, so reproduction results go to the maintainer only.
- ✅ **Beyond the slices: an MCP server.** The same core as tools for an AI assistant such as Claude Code (stdio). An assistant can search similar issues and docs, triage an issue into a draft, and read waiting drafts. It **can't approve or post**: that stays a human's decision. [Details below](#use-it-from-an-ai-assistant-mcp-server).

## Running it

### Prerequisites
- Python 3.13+
- [uv](https://docs.astral.sh/uv/) (package and environment manager)
- A [Groq](https://console.groq.com) API key, and a Groq model that supports tool use / structured outputs

### Setup
```bash
git clone https://github.com/saipriya-m-ravi/GithubTriage.git
cd GithubTriage
uv sync                      # creates .venv and installs the exact locked versions
cp .env.example .env         # Windows PowerShell: Copy-Item .env.example .env
```
Edit `.env`:
```
GROQ_API_KEY=your-key-here
GROQ_MODEL=your-chosen-groq-model
```
`.env` is git-ignored — never commit it.

### Triage an issue, then decide
Triage runs until a maintainer's decision is needed, then **pauses** — the run is saved, so the decision can come later, from a separate command.
```bash
uv run githubtriage triage samples/issues/bug_vague_version.json
```
```
type:       bug (0.99)
reasoning:  The reporter shows a traceback and says the function raises KeyError after upgrade, ...

---- draft ----
Thanks for opening this issue, @reporter11!

We've labelled this as a **bug**. A maintainer will look into it.

To help us investigate, could you add:
- the version of the project you're using (for example, 2.3.0)

_Drafted by GithubTriage — pending maintainer review._

Run: example-org/datekit#111@20261104T061416.125787Z
Waiting for approval: githubtriage approve|edit|reject example-org/datekit#111
```

| Command | What it does |
|---|---|
| `uv run githubtriage show <ref>` | Show the waiting draft, with the classification and completeness notes |
| `uv run githubtriage approve <ref>` | Post the draft as is |
| `uv run githubtriage edit <ref> --body-file reply.md` | Post your edited reply instead |
| `uv run githubtriage reject <ref> [--reason "..."]` | Post nothing |
| `uv run githubtriage retry <ref>` | Approved, but posting failed (e.g. GitHub was down): try posting again |
| `uv run githubtriage triage owner/repo#7` | Triage a **live** GitHub issue (also accepts the issue's URL) |
| `uv run githubtriage triage <source> --json` | Print the full result as JSON |
| add `-v` to any command | Show debug logs |
| `uv run githubtriage --help` | Show usage |

Live triage works anonymously for public repositories (60 GitHub requests/hour); set `GITHUB_TOKEN` (see `.env.example`) for private repositories and 5,000 requests/hour. Pull requests are refused.

**Where approved replies go:** by default to a local outbox (`.githubtriage/outbox/`) — nothing is posted to GitHub. To post real comments, set `POST_MODE=github`, `GITHUB_TOKEN`, and `POST_ALLOWED_REPOS` — **only repositories you own**; posting anywhere else is refused. Each reply carries a hidden marker, so a retry never posts it twice.

**Stale drafts aren't posted:** before posting a reply to a live issue, GithubTriage checks whether the issue was edited, or someone else commented, since it was triaged. If so, the draft is discarded and you're asked to triage again, so a reply never ignores information added in the meantime.

`<ref>` is an issue (`owner/repo#7`, meaning its one waiting draft) or an exact run id. Triaging an issue again **cancels** its waiting draft; after a reply was posted, a new triage may post again. Paused runs are stored in `.githubtriage/checkpoints.sqlite` and "posted" replies in `.githubtriage/outbox/` (relative to where you run the command; set `DATA_DIR` to change it).

Exit codes: `0` success (degraded triage runs included — errors are printed to stderr as warnings), `1` bad input or nothing waiting, `2` wrong usage. Results go to stdout; logs and warnings go to stderr.

### Duplicate finder (optional: needs Docker)
Triage also looks for earlier issues reporting the same problem. It needs a local Postgres + pgvector database and an index of the repository's past issues:
```bash
docker compose up -d                                   # set POSTGRES_PASSWORD and DATABASE_URL in .env first
uv run python debug_helper_scripts/db_check.py         # applies migrations, checks pgvector
uv run python debug_helper_scripts/index_issues.py --repo pydantic/pydantic --since 2023-07-01
```
Indexing is read-only on GitHub (`GITHUB_TOKEN` recommended). Embeddings are computed **locally on CPU** (`BAAI/bge-small-en-v1.5` via fastembed, downloaded once, ~64 MB) — no embedding API. The first run is slow (~2 issues/s on a laptop); re-runs only embed new or changed issues, so re-run it to pick up new issues.

`triage` and `show` then print a section for the maintainer — **never part of the reply**:
```
duplicates:
  possibly the same problem: #6473 [open] Make context available inside computed fields
    https://github.com/pydantic/pydantic/issues/6473
  model's reason: Both request access to validation context (ValidationInfo) inside computed_field functions…
  (unverified model suggestion: dev precision 53%, check before acting)
```
Without a database, triage still works and prints a warning (`duplicates: DatabaseNotConfigured`); set `DUPLICATES_ENABLED=false` to skip the step entirely. A repository that isn't indexed shows `not checked`.

### Docs answers for questions (optional: same database)
For issues classified as **questions**, triage searches the repository's documentation and suggests an answer **to the maintainer** — never in the public reply. Index the docs once (pydantic's `docs/` at a pinned release, read in memory from the release tarball; ~10 min on CPU):
```bash
uv run python debug_helper_scripts/index_docs.py
uv run python debug_helper_scripts/index_docs.py --query "run a validator before parsing"   # try the search
```
`triage` and `show` then print, for a question:
```
docs: closest sections (answer text hidden: answer-v1 failed its quality bar (40% of points fully supported by their source on dev)):
  [1] Validators > Field validators
      https://docs.pydantic.dev/latest/concepts/validators/#field-validators
  [2] Fields > Validate default values
      https://docs.pydantic.dev/latest/concepts/fields/#validate-default-values
  ...
```
or `docs answer: the docs don't seem to cover this; closest sections:` when the model finds no answer in them (judged correct 17 of 17 times on dev).

How it stays grounded: the model sees 5 numbered doc sections and may only answer from them. Every point must name its source **number** and carry a **verbatim quote**, and code checks that the quote really is in that source. The model never writes a link: links come from the index. Links, @mentions, HTML and promises ("will be fixed") are rejected. A failing answer is retried once, then withheld. **Why the answer text is hidden:** code can prove a quote is real, not that it supports the claim. An LLM judge from another model family measured that, and too few points passed (see [Results](#results-so-far)), so by a rule fixed before the run the maintainer sees the sections only. A repository with no docs indexed shows `not checked`; set `DOCS_ANSWERS_ENABLED=false` to skip the step.

### The web service: webhooks, worker, approval page, demo (needs Docker + a GitHub App)
The CLI above triages on demand. The service does it **when an issue is opened**, and maintainers decide on a web page:
```
issue opened ─► GitHub (signed webhook) ─► /webhook ─► job queue (Postgres) ─► worker ─► graph ─► draft
                                              202                                              │
maintainer ─► "Log in with GitHub" ─► approval page ─► approve / edit / reject ─► posted by <app>[bot]
```
**One-time setup**
1. Create a GitHub App (Settings → Developer settings → GitHub Apps): permissions **Issues: read & write** (Metadata: read is automatic), subscribe to **Issues**, a webhook URL and secret, the **Redirect URL** `http://127.0.0.1:8000/auth/callback`. Generate a private key and a client secret (Credentials tab); install the App only on repos you own.
2. In `.env`: `GITHUB_WEBHOOK_SECRET`, `GITHUB_APP_ID`, `GITHUB_APP_PRIVATE_KEY_PATH` (keep the `.pem` outside the repo), `GITHUB_APP_CLIENT_ID`, `GITHUB_APP_CLIENT_SECRET`, `SESSION_SECRET`, `CHECKPOINTER=postgres` — see `.env.example` for each.
3. Check the App: `uv run python debug_helper_scripts/github_app_check.py owner/your-repo`.

**Run it locally** (three terminals; GitHub can't reach `127.0.0.1`, so a [smee.io](https://smee.io) channel relays the webhooks — set it as the App's webhook URL and as `SMEE_URL`):
```bash
uv run uvicorn githubtriage.service.app:create_app --factory --host 127.0.0.1 --port 8000
uv run githubtriage-worker
uv run python debug_helper_scripts/smee_relay.py
```
Open a new issue on your repo; a few seconds later the draft is waiting at http://127.0.0.1:8000.

**Or run it in containers** (self-hosting: no local Python needed, only Docker and the same `.env`):
```bash
docker build -t githubtriage:local .
docker compose --profile app up -d     # database → migrations (once) → service + worker
docker compose --profile app logs -f worker
```
Then run the smee relay as above. One image runs both processes; everything that differs between installs comes from `.env` (nothing secret is baked into the image). Inside the containers compose switches the database address to the compose network, forces `CHECKPOINTER=postgres`, and mounts the App's private key read-only from `GITHUB_APP_PRIVATE_KEY_PATH`. The embedding model is pinned to one exact revision and baked into the image, and the container never downloads anything at run time. **Reproduction (R4) is off in containers:** it starts sandbox containers, and giving a container the host's Docker socket would give it root on the host. Plain `docker compose up -d` still starts only the database.

*Hosting it publicly:* not done, on purpose. [docs/HOSTING.md](docs/HOSTING.md) records how it would work, where each piece would run, and what it would cost, for a demo-only page ($0) and for the full service (~$10–15 a month).

**What protects it** (details in [docs/DESIGN.md](docs/DESIGN.md) §5.2):
- **Webhooks:** HMAC signature over the raw body checked before anything is parsed; size limit; each delivery accepted once (a single `INSERT … ON CONFLICT`); events from bots ignored (no loops); the worker re-fetches the issue instead of trusting the payload.
- **Worker:** jobs claimed with `SKIP LOCKED` (run more workers to go faster); leases return a crashed worker's job; permanent vs retryable errors; each job uses a GitHub App token narrowed to its one repo.
- **Approval page:** GitHub login keeps only your login name (your token is dropped); your role on the repo is asked fresh on every view and decision; no JavaScript, so the Content-Security-Policy forbids scripts; CSRF tokens; untrusted text always escaped. Each decision records your GitHub login.
- **Posting:** a Postgres lock per run, so two simultaneous approvals post once.

**Public demo** (`DEMO_ENABLED=true`, off by default): at `/demo` anyone can paste an issue and watch the real pipeline classify it and draft a reply — **nothing is posted or stored**. Limits: input size, 5 runs/hour per visitor, 2 at a time, a daily budget (in Postgres). Two of its samples are prompt injections; both are classified correctly.

**Operating it**
```bash
uv run githubtriage status                       # kill switch, job counts, queue/processing latency
uv run githubtriage pause --reason "bad drafts"  # kill switch: no jobs taken, nothing posted (webhooks still queued)
uv run githubtriage resume
uv run githubtriage redeliver [--apply]          # resend webhooks that never got through (GitHub doesn't retry)
```
Logs: `LOG_FORMAT=json` for one JSON object per line; secrets (tokens, keys, OAuth codes in URLs, DB passwords) are redacted and line breaks escaped in either format; each line carries the delivery, job or run it belongs to. Every draft stores the model and prompt versions that produced it (shown on the approval page).

### Use it from an AI assistant (MCP server)
GithubTriage also runs as an [MCP](https://modelcontextprotocol.io) server, so an assistant such as Claude Code or Claude Desktop can call it as tools. It runs **locally over stdio** with your own `.env`:
```bash
claude mcp add githubtriage -- uv run --directory /path/to/GithubTriage githubtriage-mcp
```
For Claude Desktop, add to its config: `{"mcpServers": {"githubtriage": {"command": "uv", "args": ["run", "--directory", "/path/to/GithubTriage", "githubtriage-mcp"]}}}`.

| Tool | What it does | Needs |
|---|---|---|
| `find_similar_issues(repo, text)` | the duplicate finder's vector search over the local index | database + index |
| `search_docs(query, repo)` | the closest docs sections, with links | database + docs index |
| `triage_issue(issue)` | the full pipeline on `owner/repo#N` or a URL → the maintainer's view of the draft | Groq; capped per session (`MCP_TRIAGE_LIMIT`, default 10) |
| `list_waiting_drafts()` / `show_draft(run_id)` | drafts from the webhook worker waiting for approval | `CHECKPOINTER=postgres` |

**Read-only on purpose.** There's no tool to approve, edit, reject or post: an assistant is an LLM, and only a human approves (on the approval page or in the CLI). `triage_issue` uses a throwaway checkpointer and stops at the approval pause, like the demo, so nothing is posted or stored. Results mark which fields hold text written by other people (issue titles, model notes about them), so the assistant treats them as data, not instructions. Errors are fixed messages, and the kill switch blocks triage here too.

### Input format
An issue file is JSON shaped like this (see [samples/issues/](samples/issues/) for 13 examples, including prompt-injection and edge cases):
```json
{
  "repo": "example-org/datekit",
  "issue_number": 101,
  "issue": {
    "title": "parse_date returns March 1st for 2024-02-30 instead of raising",
    "body": "Steps to reproduce ...",
    "author": "reporter1",
    "updated_at": "2026-10-01T09:15:00Z"
  }
}
```

### Run all samples against the real model
```bash
uv run python debug_helper_scripts/run_samples.py
```
Compares each sample's classification with [samples/issues/expected.json](samples/issues/expected.json) and prints `OK` / `MISS` per sample plus a summary. Calls the LLM — costs tokens and results can vary slightly between runs.

### Evaluate on real issues (pydantic/pydantic)
The answer key is committed ([evals/pydantic/manifest.jsonl](evals/pydantic/manifest.jsonl): issue numbers and correct types, no issue text). Issue texts are fetched to a local, gitignored file:
```bash
uv run python debug_helper_scripts/backfill_eval.py --rebuild    # needs GITHUB_TOKEN; fetches the texts once
uv run python debug_helper_scripts/run_eval.py --split dev       # calls the LLM; results are cached
uv run python debug_helper_scripts/run_eval.py --split dev --show-errors
uv run python debug_helper_scripts/run_eval.py --split test      # final measurement only: summary + logged
```
Every prediction is cached per configuration (model, reasoning effort, prompt version), so a run stopped by a rate limit resumes where it stopped and re-scoring is free. `--show-errors` works on dev only; complete test runs are appended to `evals/pydantic/test_runs.jsonl` (created by the first test run).

Duplicate finder evals (need the database and index above; answer keys are committed in `evals/pydantic/`):
```bash
uv run python debug_helper_scripts/duplicate_eval.py --split dev     # Stage 1 retrieval: recall@1/5/10/50, no LLM
uv run python debug_helper_scripts/verdict_eval.py --split dev       # Stage 2 verdict: precision, false-duplicate rate (LLM, cached)
uv run python debug_helper_scripts/verdict_review.py --check         # optional hand review of disputed dev pairs
```

Docs answer evals (need the docs index above; answer key in `evals/pydantic/docs_retrieval.jsonl`):
```bash
uv run python debug_helper_scripts/docs_retrieval_eval.py --split dev --query clean   # does search find the maintainer's page? no LLM
uv run python debug_helper_scripts/answer_eval.py --split dev                         # answers + LLM judge (resumes after a rate-limit stop)
uv run python debug_helper_scripts/answer_eval.py --split dev --label-sheet           # items for hand-checking the judge
```

### Tests and checks
```bash
uv run pytest              # all tests; uses a fake LLM, no network or API key needed
uv run ruff check .        # lint
uv run ruff format .       # format
```
Tests never call GitHub: they use hand-written fakes plus real GitHub responses recorded in `tests/fixtures/github/`. To refresh the recordings (read-only; needs `GITHUB_TOKEN` with access to the sandbox repo named in the script):
```bash
uv run python debug_helper_scripts/record_github_fixtures.py
```
Logins, e-mails and third-party text are anonymised before anything is written.

### Project layout
```
src/githubtriage/
  config.py              settings from .env (pydantic-settings)
  models.py              Issue, Classification, Completeness, DuplicateVerdict, DocsAnswer, Decision, TriageState
  llm.py                 creates the chat model and the eval judge; one retry on tool_use_failed
  issue_text.py          sanitising + truncation of issue text for prompts
  display.py             cleans untrusted text before showing it (terminal escapes, bidi)
  db.py, migrations/     Postgres connection + ordered SQL migrations
  issue_index.py         past issues → records → local embeddings → pgvector
  search.py              vector + keyword search, time-travel filter, RRF fusion
  docs_ingest.py         docs at a pinned release → heading-based chunks with live-checked links
  docs_index.py          docs chunks → pgvector (snapshot replace), search, question cleaning
  nodes/classify.py      R1: structured LLM classification + guardrails
  nodes/duplicates.py    R2: Stage 1 search + Stage 2 LLM verdict (choose, don't write)
  nodes/completeness.py  R3: is a bug report complete?
  nodes/answer.py        R5: grounded docs answer for questions (quotes checked in code)
  nodes/draft.py         R5: template-based draft reply ("please add…" from an allowlist)
  nodes/approval.py      R6: notify + pause for the maintainer's decision
  nodes/post.py          R6: stale check + idempotent posting (outbox or GitHub)
  nodes/repro.py         R4: the gate (plain code) + the reproduction node
  sandbox.py             runs a script in the locked-down Docker sandbox
  repro_tools.py         R4: run_python tool (limits in code, every run recorded)
  repro_agent.py         R4: our own ReAct loop (run_python → submit_verdict)
  repro_evidence.py      R4: checks the agent's claim against the recorded run
  model_files.py         the embedding model, pinned to one revision
  mcp_server.py          MCP server: read-only tools for AI assistants (githubtriage-mcp)
  graph.py               LangGraph workflow (code-routed)
  runs.py                starting a run (shared by CLI and worker) + provenance
  run_flags.py           per-run switches (demo runs)
  checkpointing.py       SQLite or Postgres checkpoints, run ids, waiting/stuck runs
  github_client.py       small httpx GitHub REST client (errors, retries, pagination)
  github_app.py          GitHub App auth: JWT → repo-narrowed installation tokens
  github_identity.py     who posts: the App's bot, else the personal token
  github_issues.py       issue refs/URLs; GitHub JSON → TriageState
  repo_names.py          the one owner/name validation rule
  jobs.py                the Postgres job queue: enqueue (dedupe), claim, retry, leases
  worker.py              the worker process (githubtriage-worker)
  kill_switch.py         pause / resume, read at runtime from Postgres
  redelivery.py          find and resend lost webhook deliveries
  logging_setup.py       one log setup: text/JSON, redaction, one line per event, ids
  observability.py       LangSmith tracing + run metadata
  cli.py                 command-line adapter
  service/               FastAPI: app.py (health, headers), webhooks.py, auth.py
                         (GitHub login), approval.py, demo.py, templates/, static/
  evaluation/            eval set + scoring: labels.py (answer key from label history),
                         dataset.py (collection), split.py (dev/test), runner.py
                         (cache, pacing), metrics.py, completeness_labels.py (R3 kit),
                         duplicates.py (pairs via GraphQL duplicateOf), retrieval.py,
                         verdict.py (negatives, precision), docs_retrieval.py
                         (docs answer key, recall), answer_judge.py (LLM judge)
tests/                   pytest suite (shared fakes in conftest.py)
tests/fixtures/github/   recorded, anonymised GitHub responses
tests/fixtures/webhooks/ recorded, anonymised real webhook deliveries
evals/pydantic/          committed eval data: manifest, frequencies, test-run log, R3 labelling guide
samples/issues/          sample issues + expected.json
debug_helper_scripts/    run_samples, show_run, record_github_fixtures, backfill_eval,
                         run_eval, completeness_labelling, run_completeness_eval,
                         db_check, index_issues, similar_issues, duplicate_eval,
                         verdict_eval, verdict_review, docs_chunks, index_docs,
                         docs_retrieval_eval, answer_question, answer_eval,
                         github_app_check, smee_relay, record_webhook_fixture
docker-compose.yml       Postgres 17 + pgvector (127.0.0.1); --profile app: migrate, service, worker
Dockerfile               the service image (one image for service + worker)
sandbox/Dockerfile       the reproduction sandbox image (pydantic 2.14.4, no pip)
docs/DESIGN.md           design decisions, threat model, eval results
docs/CASE_STUDY.md       the five-minute version
docs/HOSTING.md          how hosting would work (not deployed, by decision)
```

## Design

### Stack
| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.13+ | Ecosystem default |
| Orchestration | LangGraph | Explicit state graphs, checkpointing, HITL interrupts built in |
| LLM | Groq via LangChain (`langchain-groq`) | One-line structured output, automatic LangSmith tracing, provider switch is a one-line change |
| Schemas | Pydantic | Structured outputs, validation |
| API | FastAPI | Webhook receiver + approval endpoints |
| Storage | Postgres + pgvector | One DB for vectors, checkpoints, and app data — less to operate |
| Queue | A Postgres job table + worker process (`SKIP LOCKED`) | Durable, no extra service; webhooks return in milliseconds |
| Identity | A GitHub App | Its own bot account; tokens narrowed per repo, 1-hour lifetime |
| Sandbox | Docker (no network, read-only, no capabilities) | Runs untrusted snippets for R4; local, free, every flag tested by attack |
| Assistant access | MCP server (Python SDK 2.x, stdio) | Any MCP client can use the same core; read-only, local, no endpoint to secure |
| Observability | LangSmith + structured logs | Traces, tokens, cost, latency; JSON logs with redaction and correlation ids |
| UI | FastAPI + Jinja, no JavaScript | Approval page + public demo; no scripts lets the CSP forbid them |
| Deploy | Docker → a small host + managed Postgres | Deferred: host and budget to be decided |

### Target architecture
```
GitHub webhook ──> FastAPI ──> job queue ──> LangGraph workflow (code-routed)

   ┌─ Classifier (1 LLM call) ───────────────┐
   │                                         ├─► join ─► bug? ─no────────────────┐
   └─ Duplicate finder (vector RAG + 1 LLM) ─┘            │yes                    │
      (its suggestion: maintainer view only)              ▼                       │
                                         Completeness (rule + LLM)                │
                                                          │                       │
                                          complete bug with a snippet? ─no───────►│
                                                          │yes                    │
                                                          ▼                       ▼
                                          Repro agent (ReAct, sandbox) ───► Responder
                                                                          (templates + grounded
                                                                           LLM for questions)
                                                                                  │
                                   notify ─► HITL interrupt: maintainer approves (FastAPI page)
                                                                                  │
                                   stale check ─► post comment / apply labels via GitHub API
```
Built so far: webhook → job queue → worker → classifier ∥ duplicate finder → join → completeness (bugs) **or** grounded docs answer (questions, maintainer view only) → template responder → approval (web page or CLI) → stale check → post (by the App's bot). For complete bug reports with a pydantic snippet, the repro agent runs between the completeness check and the responder (off by default: `REPRO_ENABLED`; needs Docker).
Routing is done by code, not an LLM supervisor — see [docs/DESIGN.md](docs/DESIGN.md) §4 for why.

## Results so far

**R1 classification on real pydantic issues** — `openai/gpt-oss-120b` (low reasoning effort), prompt `classify-v1`, one run.

| Split | Issues | Accuracy | Macro-F1 | On issues the maintainer kept as filed | On issues the maintainer relabelled |
|---|---|---|---|---|---|
| dev (tuning) | 115 | 63.5% | 61.6% | 95.0% (n=60) | 29.1% (n=55) |
| **test (measured once)** | 122 | **62.5%** | **60.0%** | **88.9%** (63 answered of 65) | 33.3% (n=57) |

Baselines on the same test issues: **trusting the reporter's chosen form 44.2%** (and 0 of 60 questions across the whole set — not one question was filed as a question), **always "bug" 25.4%**. The test row is the result to quote; with ~60 issues per group, one run carries roughly ±8 points of uncertainty.

What the numbers mean:
- **The answer key** comes from each issue's label *history*, not its final label: pydantic's issue forms add labels automatically, so a label is trusted (gold) only when a maintainer applied or confirmed it.
- **95% vs 29%.** Most misses are issues *written as bug reports* that a maintainer later diagnosed as intended behaviour (→ question) or a docs gap. R1 decides **what the reporter is asking**; that diagnosis needs knowledge the text doesn't contain, so it's a known limit for the knowledge-based steps (duplicates, docs-grounded answers).
- **Confidence isn't usable for routing:** on test, 0.976 average when right vs 0.952 when wrong (ECE 0.342), so only `unclear` sends an issue to a human.
- **An abstention experiment failed** by criteria fixed in advance (the model never said `unclear`) and wasn't shipped.
- Cost ~$0.22 per 1,000 issues; p50 latency 2.6s. The binding constraint is the provider's rate limit, not money.

**R3 completeness check** (`completeness-v1`) against 50 hand-labelled bug reports (25 dev / 25 test, labelled blind): on the test split, **6 of 25 replies would ask for something the reporter already gave** (mostly repro steps), and **1 missed ask** — R3 errs towards asking. A tighter `logs` wording halved nagging replies on dev but missed its pre-registered bar, so it wasn't adopted. About 1 call in 10 failed to produce structured output (counted, not scored). A retry has since been added and tested; re-measuring it is pending.

**R2 duplicate finder, Stage 1 (retrieval)** on 97 real duplicate pairs from pydantic (GitHub's "closed as duplicate of", 48 dev / 49 test), searching only issues created *before* each duplicate: the true duplicate is among the **top 5 candidates for 67.3%** of test pairs (vector search). Keyword search and hybrid (RRF) fusion were measured and lost — Postgres's ranking has no IDF, so even with a common-word filter the keyword list mostly added noise near the top.

**R2 Stage 2 (the verdict)** on dev — 31 duplicates whose target Stage 1 found, plus 30 issues *not* closed as duplicates: it named the right issue for **25 of 31 (recall 80.6%)**, but also called **17 of 30 ordinary issues duplicates**. **Precision 53.2%, false-duplicate rate 56.7% → fails the criteria fixed before the run** (≥ 80% and ≤ 10%). Part of this is the answer key's fault: maintainers don't always mark a repeat as a duplicate. A **blinded review** of the disputed pairs, mixed with hidden control pairs, agreed with the key on 7 of 8 controls. It raised precision to 72–83% but left the false-duplicate rate at **35–44%**, still far from 10%, so the noise explains part of the gap, not the failure. **Consequence, by design:** the suggestion goes to the maintainer only, labelled with its measured precision; the bot never says "duplicate" publicly. The test split was not run: there's no candidate to confirm.

**R5 docs answers** on 68 closed pydantic questions where a maintainer linked the docs (34 dev / 34 test):
- **Retrieval:** the maintainer's page is among the 5 sources for 76.5% of test questions, against 64.7% for a popularity baseline. That misses the pre-registered +15-point bar.
- **Answers:** the answerer is `gpt-oss-120b` and the judge is `qwen3.8-27b`. The judge agrees with blind hand labels on 18 of 20 items.
- **Most points are only partly supported.** The quotes are real, but the claim goes further than the quote says. Point support rate: **dev 40.0%, test 46.2%** (bar 80%), so the answer text stays hidden.
- **"The docs don't cover this" is mostly right:** 17/17 on dev, 6/8 on test.
- On test, 9 judge calls were lost to a network error. Even if every unjudged point were supported, the rate would be 62.2%, so the verdict holds.

**R4 reproduction agent** on the 40 most recent pydantic bug reports with a runnable snippet (20 dev / 20 test). The question: does the reported behaviour happen on pydantic 2.14.4? Labels were written before any agent run.

| Dev (17 decidable) | Answered | Accuracy on answered | Wrong verdicts |
|---|---|---|---|
| Baseline: run the snippet as written | 94% | 62.5% | 6 |
| **Agent** + evidence check | **71%** | **100%** | **0** |

- **It fails a criterion fixed in advance** (answer at least as often as the baseline), so the public reply never mentions reproduction. The maintainer sees the verdict and the evidence run.
- **Every abstention was a correct claim that the evidence check refused.** The check matches error names in the output. On two issues the reporter's snippet raises an error *on purpose*: the baseline was fooled into "reproduced", while the agent correctly said "not reproduced", and the check still refused the claim. That's the cost of never trusting the model's word.
- **The agent never needed a second run:** on these snippets its value was in reading the output, not in iterating.
- **Test split (run once, same setup) confirms it:** agent **76.5% answered, 100% accurate, 0 wrong**, against the baseline's 94.1% answered, 62.5% accurate and 6 wrong. FAIL on coverage again, so the decision stands.

Full method, caveats and decisions: [docs/DESIGN.md](docs/DESIGN.md) → R1 → "Eval ground truth" onwards, R2, R3, R4 and R5.

### Metrics to be reported
- Label accuracy / macro-F1 vs. maintainer labels — *measured: test 62.5% / 60.0%, 88.9% on issues kept as filed (above)*
- Duplicate detection recall@5 — *measured: test 67.3% (Stage 1); Stage 2 dev precision 53.2%, 72–83% after a blinded label review (still failed its false-duplicate bar)*
- Response quality score (LLM-as-judge with a rubric, spot-checked by hand) — *measured: R5 point support rate, test 46.2% (dev 40.0%; failed its 80% bar); judge 90% agreement with hand labels*
- Tool-call correctness rate — *R4 (dev): every verdict cited a real recorded run (code-enforced); format failures (text instead of a tool call) are answered and retried, never parsed*
- p50/p95 latency and cost per issue, before and after optimization — *measured from recorded eval data (`debug_helper_scripts/cost_pass.py`, gpt-oss-120b at $0.15/$0.60 per 1M tokens): R1 $0.22, R2 verdict $0.40, R3 $0.33, R5 ~$0.61, R4 agent ~$0.77 per 1,000 calls. **About $0.91 per 1,000 issues** over pydantic's real mix of issue types (reproduction off; a bug with reproduction ≈ $1.73 per 1,000). LLM time on the bug path (R1 ∥ R2, then R3): p50 ≈ 4.9 s, worst case p95 ≈ 18.8 s. Service, end to end (webhook received → draft waiting), from the job table: queue ~1.7 s + work ~11 s — only 2 real jobs so far, so not yet a distribution (`githubtriage status` reports it as more arrive)*
- Prompt-injection test pass rate