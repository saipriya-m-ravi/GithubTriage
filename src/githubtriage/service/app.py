"""FastAPI app skeleton (slice 7 module 1): app factory + health checks.

Run locally (binds to this machine only):

    uv run uvicorn githubtriage.service.app:create_app --factory --host 127.0.0.1 --port 8000

Two health endpoints, because a platform asks two different questions:

- /healthz (liveness): "is the process alive?" Checks nothing else. If it checked
  the database, a database blip would make the platform RESTART every instance,
  which fixes nothing and makes the outage worse.
- /readyz (readiness): "can it do work right now?" Checks the dependencies. A
  failure only takes the instance out of traffic until it recovers.

Both are public, so they answer with fixed words only, never exception text
(a driver message can contain the database URL, which contains the password).
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Response, status

from githubtriage import db
from githubtriage.config import settings
from githubtriage.jobs import enqueue_job
from githubtriage.observability import configure_tracing
from githubtriage.service import webhooks
from githubtriage.service.webhooks import Enqueue

logger = logging.getLogger(__name__)

CheckResult = Literal["ok", "unavailable", "not_configured"]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Startup, before the first request: same order as the CLI — tracing is
    # configured before any LangChain code runs (the SDK caches env values).
    configure_tracing(settings)
    yield
    # Shutdown: nothing to close yet (the worker and connection pool come later).


def check_database() -> CheckResult:
    try:
        db.ping()
    except db.DatabaseNotConfigured:
        return "not_configured"
    except db.DatabaseUnavailable:
        # Logged for us (with the type only), not returned to the caller.
        logger.warning("readiness: database unavailable")
        return "unavailable"
    return "ok"


def create_app(*, enqueue: Enqueue | None = None) -> FastAPI:
    """A new app. A factory (not a module-level app) so each test gets a fresh
    one and nothing runs at import time.

    `enqueue` stores each accepted webhook job: by default the Postgres queue
    (jobs.enqueue_job); tests pass a fake.
    """
    app = FastAPI(
        title="GithubTriage",
        lifespan=lifespan,
        # No interactive docs or schema on a public service: they list every
        # endpoint for anyone. Nothing here is for third-party API clients.
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    # `is None`, not `or`: a fake queue that is empty (an empty list is falsy)
    # would otherwise be replaced by the REAL queue — that happened in a test
    # run and wrote test jobs to the real database.
    app.state.enqueue = enqueue if enqueue is not None else enqueue_job
    app.include_router(webhooks.router)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    # A plain `def` (not `async def`): FastAPI runs it in a thread pool, so the
    # blocking database call can't stall the event loop for other requests.
    @app.get("/readyz")
    def readyz(response: Response) -> dict:
        checks = {"database": check_database()}
        # The database is required (module 4): the job queue lives there, so
        # without it no webhook can be accepted. Missing counts as not ready.
        ready = all(result == "ok" for result in checks.values())
        if not ready:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "ok" if ready else "unavailable", "checks": checks}

    return app
