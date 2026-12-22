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
from githubtriage.observability import configure_tracing
from githubtriage.service import webhooks
from githubtriage.service.webhooks import Enqueue, log_only_enqueue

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

    `enqueue` receives each accepted webhook job. Tests pass a list's append;
    the real queue arrives in module 5 (until then: log only, nothing runs).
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
    app.state.enqueue = enqueue or log_only_enqueue
    app.include_router(webhooks.router)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    # A plain `def` (not `async def`): FastAPI runs it in a thread pool, so the
    # blocking database call can't stall the event loop for other requests.
    @app.get("/readyz")
    def readyz(response: Response) -> dict:
        checks = {"database": check_database()}
        # "not_configured" doesn't make the service unready yet: only R2/R5 use
        # the database today. That changes when checkpoints move to Postgres
        # (module 5) — then the database becomes required.
        ready = "unavailable" not in checks.values()
        if not ready:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "ok" if ready else "unavailable", "checks": checks}

    return app
