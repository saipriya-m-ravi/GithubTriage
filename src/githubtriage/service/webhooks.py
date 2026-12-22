"""GitHub webhook receiver (slice 7 module 2): verify, parse, enqueue, answer fast.

Order matters, and each step happens before the next is allowed to run:

1. Size limit — while reading the body, so a huge request is cut off early.
2. Signature — HMAC-SHA256 of the RAW bytes with the shared secret, compared in
   constant time. Nothing is parsed before this passes: until then the body is
   anonymous internet input.
3. Parse — JSON, then a small Pydantic model of the few fields we use.
4. Enqueue a job that holds only identifiers (repo, issue number, delivery id).
   The worker re-fetches the issue from the API instead of trusting the payload:
   events can arrive late or out of order, and the issue may have been edited.
5. Answer 202 at once — GitHub waits ~10 s; a triage takes much longer.
"""

import hashlib
import hmac
import json
import logging
from collections.abc import Callable
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from githubtriage.config import settings
from githubtriage.repo_names import REPO_PATTERN

logger = logging.getLogger(__name__)

# GitHub caps deliveries at 25 MB; an `issues` payload is tens of KB (an issue
# body is at most 65,536 characters). 1 MB is generous and keeps a flood cheap.
MAX_BODY_BYTES = 1_000_000
SIGNATURE_PREFIX = "sha256="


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
    sender_type: str  # "User" or "Bot" — module 4 uses it against bot loops


Enqueue = Callable[[WebhookJob], None]


def log_only_enqueue(job: WebhookJob) -> None:
    """Placeholder until the job queue exists (module 5): log, don't run."""
    logger.info(
        "webhook job accepted (queue not built yet): %s#%d delivery=%s",
        job.repo,
        job.issue_number,
        job.delivery_id,
    )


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
    if not delivery_id:
        return reply(400, "bad_request")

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
    request.app.state.enqueue(job)
    return reply(202, "accepted")
