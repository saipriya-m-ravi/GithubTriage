"""GitHub webhook receiver (slice 7 modules 2 + 4): verify, parse, enqueue, answer fast.

Order matters, and each step happens before the next is allowed to run:

1. Size limit — while reading the body, so a huge request is cut off early.
2. Signature — HMAC-SHA256 of the RAW bytes with the shared secret, compared in
   constant time. Nothing is parsed before this passes: until then the body is
   anonymous internet input.
3. Parse — JSON, then a small Pydantic model of the few fields we use.
4. Loop guard — events caused by a bot (ours included) are ignored.
5. Enqueue a job that holds only identifiers (repo, issue number, delivery id).
   The worker re-fetches the issue from the API instead of trusting the payload:
   events can arrive late or out of order, and the issue may have been edited.
   The enqueue is also the dedupe (one INSERT, see jobs.py): a repeat → 200
   "duplicate"; the queue down → 503, so GitHub records the delivery as failed.
6. Answer 202 at once — GitHub waits ~10 s; a triage takes much longer.
"""

import hashlib
import hmac
import json
import logging
from collections.abc import Callable
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from githubtriage import db
from githubtriage.config import settings
from githubtriage.logging_setup import bind
from githubtriage.repo_names import REPO_PATTERN

logger = logging.getLogger(__name__)

# GitHub caps deliveries at 25 MB; an `issues` payload is tens of KB (an issue
# body is at most 65,536 characters). 1 MB is generous and keeps a flood cheap.
MAX_BODY_BYTES = 1_000_000
SIGNATURE_PREFIX = "sha256="
# X-GitHub-Delivery is a GUID (36 characters). Anything much longer is not
# GitHub's, and it goes into a database column.
MAX_DELIVERY_ID_CHARS = 100


# --- the job handed to the worker -------------------------------------------


class WebhookJob(BaseModel):
    """Identifiers only. No title or body: the worker fetches the current issue."""

    model_config = ConfigDict(frozen=True)

    delivery_id: str
    event: Literal["issues"]
    action: Literal["opened"]
    repo: str
    issue_number: int
    installation_id: int | None  # set when the GitHub App sent it (module 3)
    sender_login: str
    sender_type: str  # "User" or "Bot"


# Stores the job durably. True = new, False = a repeat (already queued).
# The real one is jobs.enqueue_job (Postgres); tests pass a fake.
Enqueue = Callable[[WebhookJob], bool]


# --- the slice of GitHub's payload we read -----------------------------------
# extra="ignore": GitHub adds fields over time; we name only what we use.


class _Repository(BaseModel):
    model_config = ConfigDict(extra="ignore")
    full_name: str

    @field_validator("full_name")
    @classmethod
    def owner_slash_name(cls, value: str) -> str:
        if not REPO_PATTERN.fullmatch(value):
            raise ValueError("not owner/name")
        return value


class _Issue(BaseModel):
    model_config = ConfigDict(extra="ignore")
    number: int = Field(gt=0)


class _Sender(BaseModel):
    model_config = ConfigDict(extra="ignore")
    login: str
    type: str


class _Installation(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: int


class IssuesEvent(BaseModel):
    model_config = ConfigDict(extra="ignore")
    action: str
    repository: _Repository
    issue: _Issue
    sender: _Sender
    installation: _Installation | None = None


# --- the checks ----------------------------------------------------------------


class BodyTooLarge(Exception):
    pass


async def read_limited_body(request: Request, limit: int) -> bytes:
    """The raw body, refusing more than `limit` bytes.

    Content-Length is checked first (cheap), but it can be absent or a lie, so
    the stream is counted as it arrives too.
    """
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > limit:
        raise BodyTooLarge
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise BodyTooLarge
        chunks.append(chunk)
    return b"".join(chunks)


def signature_is_valid(secret: bytes, body: bytes, header: str | None) -> bool:
    """Does `X-Hub-Signature-256` match HMAC-SHA256(secret, body)?

    compare_digest takes the same time wherever the strings differ. A normal
    `==` stops at the first wrong character, and measuring that time difference
    lets an attacker guess a valid signature one character at a time.
    """
    if not header or not header.startswith(SIGNATURE_PREFIX):
        return False
    expected = hmac.new(secret, body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header.removeprefix(SIGNATURE_PREFIX))


def reply(status_code: int, status: str, **extra) -> JSONResponse:
    # Fixed words only: the caller may be anyone until the signature is checked.
    return JSONResponse({"status": status, **extra}, status_code=status_code)


# --- the endpoint -------------------------------------------------------------

router = APIRouter()


@router.post("/webhook")
async def webhook(request: Request) -> JSONResponse:
    secret = (
        settings.github_webhook_secret.get_secret_value()
        if settings.github_webhook_secret
        else ""
    )
    if not secret:
        # Fail closed: no secret means we can't tell GitHub from anyone else.
        logger.error("webhook refused: GITHUB_WEBHOOK_SECRET is not set")
        return reply(503, "not_configured")

    try:
        body = await read_limited_body(request, MAX_BODY_BYTES)
    except BodyTooLarge:
        return reply(413, "too_large")

    if not signature_is_valid(
        secret.encode(), body, request.headers.get("x-hub-signature-256")
    ):
        logger.warning("webhook refused: bad or missing signature")
        return reply(401, "bad_signature")

    # From here on the delivery is from GitHub (it knew the secret).
    event = request.headers.get("x-github-event", "")
    delivery_id = request.headers.get("x-github-delivery", "")
    if not delivery_id or len(delivery_id) > MAX_DELIVERY_ID_CHARS:
        return reply(400, "bad_request")

    # Every log line from here on carries the delivery id: the same id the
    # worker binds for the job, and that the run's provenance records.
    with bind(delivery=delivery_id):
        return await _handle_delivery(request, body, event, delivery_id)


async def _handle_delivery(
    request: Request, body: bytes, event: str, delivery_id: str
) -> JSONResponse:
    try:
        payload = json.loads(body)
    except ValueError:
        return reply(400, "bad_request")

    if event == "ping":
        # Sent once when the webhook is created: proves the URL and secret work.
        return reply(200, "pong")
    if event != "issues":
        return reply(200, "ignored", reason="event")

    try:
        parsed = IssuesEvent.model_validate(payload)
    except ValidationError:
        logger.warning("webhook %s: issues payload not understood", delivery_id)
        return reply(400, "bad_request")

    if parsed.sender.type == "Bot":
        # Loop guard, checked before anything else is done with the event. Every
        # GitHub App acts as an account of type "Bot" — ours included (module 3:
        # saipriya-githubtriage[bot]). Our own actions must never trigger us
        # again (comment → event → triage → comment → ...), and other bots'
        # issues aren't reports from people. A local check: no API call, so it
        # works even when GitHub is slow.
        return reply(200, "ignored", reason="bot")

    if parsed.action != "opened":
        # edited / closed come later (stale drafts, re-embedding for R2).
        return reply(200, "ignored", reason="action")

    job = WebhookJob(
        delivery_id=delivery_id,
        event="issues",
        action="opened",
        repo=parsed.repository.full_name,
        issue_number=parsed.issue.number,
        installation_id=parsed.installation.id if parsed.installation else None,
        sender_login=parsed.sender.login,
        sender_type=parsed.sender.type,
    )
    try:
        # The enqueue blocks on the database: run it in the thread pool, not on
        # the event loop that every other request shares.
        is_new = await run_in_threadpool(request.app.state.enqueue, job)
    except (db.DatabaseNotConfigured, db.DatabaseUnavailable):
        # NOT 202: GitHub must record this delivery as failed, so it can be
        # redelivered. (GitHub doesn't retry failed deliveries by itself.)
        logger.error("webhook %s: job queue unavailable", delivery_id)
        return reply(503, "unavailable")
    if not is_new:
        # A repeat: already queued once. 200, so GitHub stops resending it.
        logger.info("webhook duplicate: %s#%d", job.repo, job.issue_number)
        return reply(200, "duplicate")
    logger.info("webhook accepted: %s#%d", job.repo, job.issue_number)
    return reply(202, "accepted")
