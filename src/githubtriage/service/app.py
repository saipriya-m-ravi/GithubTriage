"""The web service: health checks (module 1), webhooks (2–4), approval page (7).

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
import secrets
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractContextManager, asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, Request, Response, status
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from githubtriage import db
from githubtriage.checkpointing import open_checkpointer
from githubtriage.config import settings
from githubtriage.graph import build_graph
from githubtriage.jobs import enqueue_job, recent_runs
from githubtriage.logging_setup import configure_logging
from githubtriage.observability import configure_tracing
from githubtriage.service import approval, auth, demo, webhooks
from githubtriage.service.webhooks import Enqueue

logger = logging.getLogger(__name__)

CheckResult = Literal["ok", "unavailable", "not_configured"]

# The pages run no scripts at all, so the policy can forbid them outright: even
# if some text escaped Jinja's escaping, the browser would refuse to run it.
CONTENT_SECURITY_POLICY = (
    "default-src 'none'; style-src 'self'; img-src 'self'; "
    "form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
)
SECURITY_HEADERS = {
    "Content-Security-Policy": CONTENT_SECURITY_POLICY,
    "X-Content-Type-Options": "nosniff",  # no guessing a file's type
    "X-Frame-Options": "DENY",  # no framing (clickjacking), older browsers
    # Run ids in our URLs name repos and issues: don't leak them to links.
    "Referrer-Policy": "no-referrer",
}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Startup, before the first request. Same order as the CLI — tracing is
    # configured before any LangChain code runs (the SDK caches env values).
    # (Logging is configured earlier, in create_app.)
    configure_tracing(settings)
    # The approval page resumes runs, so it needs the same checkpointer as the
    # worker (CHECKPOINTER). Opened once, closed at shutdown.
    with app.state.checkpointer_factory() as saver:
        app.state.saver = saver
        app.state.graph = build_graph(checkpointer=saver)
        yield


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


def create_app(
    *,
    enqueue: Enqueue | None = None,
    checkpointer_factory: Callable[[], AbstractContextManager] | None = None,
    list_recent_runs: Callable[[], list[str]] | None = None,
    github_transport: httpx.BaseTransport | None = None,
    now: Callable[[], datetime] | None = None,
    demo_budget: Callable[[int], bool] | None = None,
) -> FastAPI:
    """A new app. A factory (not a module-level app) so each test gets a fresh
    one and nothing runs at import time.

    Every outside dependency can be replaced (tests): `enqueue` stores webhook
    jobs (default: the Postgres queue), `checkpointer_factory` opens the
    checkpointer (default: CHECKPOINTER), `list_recent_runs` lists the
    worker's runs, `github_transport` answers the login's GitHub calls.
    """
    # Logging first, here rather than at startup: uvicorn calls this factory
    # before it logs "Started server process", so even those lines come out
    # in our format (found live: configured at startup, the first two lines
    # were still uvicorn's plain text). Takes over uvicorn's own handlers.
    configure_logging()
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
    app.state.checkpointer_factory = checkpointer_factory or open_checkpointer
    app.state.recent_runs = list_recent_runs or recent_runs
    app.state.github_transport = github_transport
    app.state.now = now or (lambda: datetime.now(UTC))
    # Public demo limits (module 8): per visitor, at once, per day.
    app.state.demo_visitors = demo.VisitorLimiter()
    app.state.demo_slots = threading.BoundedSemaphore(settings.demo_max_concurrent)
    app.state.demo_budget = demo_budget or demo.take_daily_slot

    # The session cookie holds only the login name, a CSRF token and the
    # OAuth state — signed (tamper-proof), not secret. Without a configured
    # secret, a random one per process: login is off then anyway.
    session_secret = (
        settings.session_secret.get_secret_value()
        if settings.session_secret
        else secrets.token_urlsafe(32)
    )
    app.add_middleware(
        SessionMiddleware,
        secret_key=session_secret,
        session_cookie="githubtriage_session",
        max_age=auth.SESSION_HOURS * 3600,
        same_site="lax",  # not sent on cross-site POSTs (CSRF), sent on links
        https_only=settings.public_url.startswith("https://"),
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        if response.headers.get("content-type", "").startswith("text/html"):
            # Pages show drafts to one logged-in person: never cache them.
            response.headers["Cache-Control"] = "no-store"
        return response

    app.mount(
        "/static",
        StaticFiles(directory=Path(__file__).parent / "static"),
        name="static",
    )
    app.include_router(webhooks.router)
    app.include_router(auth.router)
    app.include_router(approval.router)
    app.include_router(demo.router)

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
