"""Logging for every entry point — CLI, worker, web service (slice 7 module 9).

    configure_logging()            # once, at startup

One handler on the root logger, so our modules, uvicorn and libraries all end
up in the same place, in the same format:

- LOG_FORMAT=text (default): readable lines for a terminal.
- LOG_FORMAT=json: one JSON object per line, for a log service to search
  ("all job events for issue #5") instead of grepping free text.

Two defences apply to EVERY line, whatever wrote it:

1. Log injection. Logs contain text we don't control (issue titles, URLs,
   exception messages). A newline in it could start a fake line —
   "...\\n2026-12-22 ERROR approval: approved by admin" — that a reader or a
   log tool takes as real. JSON escapes newlines by itself; in text mode we
   escape them. Either way one event is exactly one line.
2. Redaction. Secrets must not reach logs, even by accident: tokens (GitHub,
   Groq, LangSmith, JWTs, Bearer headers), passwords in database URLs, and
   OAuth values in URLs — uvicorn's access log printed
   `/auth/callback?code=…&state=…` in module 7. Patterns are replaced in the
   final text, after formatting, so a secret can't slip through an argument
   or a traceback.

Uvicorn configures its own loggers before our app exists; configure_logging
takes them over (their handlers removed, records passed up to ours), which is
also why our INFO lines finally show under uvicorn.
"""

import json
import logging
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime

from githubtriage.config import settings

# (pattern, replacement): applied in order to the final text of every record.
REDACTIONS = [
    # OAuth and token values passed in URLs.
    (
        re.compile(r"([?&](?:code|state|access_token|client_secret|token)=)[^&\s\"']+"),
        r"\1[redacted]",
    ),
    # "Authorization: Bearer <x>" / "token <x>".
    (re.compile(r"(?i)\b(bearer|token)\s+[A-Za-z0-9._~+/=-]{8,}"), r"\1 [redacted]"),
    # GitHub tokens: ghp_ (classic), gho_ ghu_ (OAuth/user), ghs_ (installation), ghr_, github_pat_.
    (re.compile(r"\bgh[oprsu]_[A-Za-z0-9]{20,}"), "[redacted-github-token]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"), "[redacted-github-token]"),
    (re.compile(r"\bgsk_[A-Za-z0-9]{20,}"), "[redacted-groq-key]"),
    (re.compile(r"\blsv2_[A-Za-z0-9_]{20,}"), "[redacted-langsmith-key]"),
    # JSON Web Tokens (e.g. the GitHub App's JWT): three base64url parts.
    (
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
        "[redacted-jwt]",
    ),
    # The password in a database URL.
    (re.compile(r"(postgres(?:ql)?://[^:/\s@]+:)[^@\s]+@"), r"\1[redacted]@"),
    # A PEM private key, should one ever be printed.
    (
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
            re.DOTALL,
        ),
        "[redacted-private-key]",
    ),
]

# Standard LogRecord attributes; anything else on a record came from
# `extra={...}` and is written as its own JSON field.
_STANDARD = set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {
    "message",
    "asctime",
    "taskName",
    # uvicorn repeats each message with terminal colour codes: noise in a log
    # service (found live).
    "color_message",
}
OUR_HANDLER = "_githubtriage_handler"
NOISY = {"httpx": logging.WARNING, "httpcore": logging.WARNING}


# --- correlation ids (slice 7 module 11) --------------------------------------
# Fields that every line logged inside a `with bind(...)` block carries — also
# lines from deeper code that knows nothing about them (the GitHub client, a
# graph node). A ContextVar, so concurrent requests and jobs don't mix: each
# has its own context (threads started via asyncio / anyio copy it).
# Default None, not {}: one shared mutable default would be the same dict in
# every context — a single accidental write would leak into all of them.
_context: ContextVar[dict | None] = ContextVar("githubtriage_log_context", default=None)


@contextmanager
def bind(**fields) -> Iterator[None]:
    """`with bind(delivery=..., job=...):` — tag every log line in the block."""
    token = _context.set({**context_fields(), **fields})  # a new dict each time
    try:
        yield
    finally:
        _context.reset(token)


def context_fields() -> dict:
    return dict(_context.get() or {})


class _ContextFilter(logging.Filter):
    """Copies the bound fields onto each record (as extras)."""

    def filter(self, record: logging.LogRecord) -> bool:
        fields = context_fields()
        for key, value in fields.items():
            if not hasattr(record, key):
                setattr(record, key, value)
        record._context_keys = tuple(fields)
        return True


def redact(text: str) -> str:
    for pattern, replacement in REDACTIONS:
        text = pattern.sub(replacement, text)
    return text


def one_line(text: str) -> str:
    """Escape anything that could break a line: newlines, carriage returns,
    and other control characters (a terminal escape could also rewrite what a
    reader sees)."""
    return "".join(
        c if c.isprintable() or c == "\t" else c.encode("unicode_escape").decode()
        for c in text
    )


class _Base(logging.Formatter):
    def parts(self, record: logging.LogRecord) -> tuple[str, str | None]:
        message = redact(record.getMessage())
        exc = None
        if record.exc_info:
            exc = redact(self.formatException(record.exc_info))
        return message, exc


class TextFormatter(_Base):
    def format(self, record: logging.LogRecord) -> str:
        message, exc = self.parts(record)
        ts = datetime.fromtimestamp(record.created, UTC).strftime("%Y-%m-%d %H:%M:%S")
        line = f"{ts} {record.levelname} {record.name}: {one_line(message)}"
        keys = getattr(record, "_context_keys", ())
        if keys:  # correlation ids, e.g. [delivery=… job=81]
            tags = " ".join(f"{k}={getattr(record, k)}" for k in keys)
            line += f" [{one_line(redact(tags))}]"
        if exc:
            # The traceback stays readable but on the same line: one event,
            # one line, so a fake line can't hide inside it either.
            line += " | " + one_line(exc)
        return line


class JsonFormatter(_Base):
    def format(self, record: logging.LogRecord) -> str:
        message, exc = self.parts(record)
        event = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": message,
        }
        for key, value in vars(record).items():
            if key not in _STANDARD and not key.startswith("_"):
                event[key] = redact(value) if isinstance(value, str) else value
        if record.name == "uvicorn.access" and isinstance(record.args, tuple):
            # uvicorn passes (client, method, path, http_version, status).
            client, method, path, _, status = (record.args + (None,) * 5)[:5]
            event["http"] = {
                "client": client,
                "method": method,
                "path": redact(str(path)),
                "status": status,
            }
        if exc:
            event["exc"] = exc
        # json.dumps escapes newlines and control characters: always one line.
        return json.dumps(event, default=str, ensure_ascii=False)


def configure_logging(level: str | None = None, fmt: str | None = None) -> None:
    """Install our one handler on the root logger (replacing a previous one of
    ours, leaving others — e.g. pytest's — alone) and route uvicorn to it."""
    level = (level or settings.log_level).upper()
    fmt = fmt or settings.log_format
    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, OUR_HANDLER, False):
            root.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter() if fmt == "json" else TextFormatter())
    handler.addFilter(_ContextFilter())
    setattr(handler, OUR_HANDLER, True)
    root.addHandler(handler)
    root.setLevel(level)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uv = logging.getLogger(name)
        uv.handlers.clear()  # uvicorn's own, unredacted handlers
        uv.propagate = True
    for name, noisy_level in NOISY.items():
        # Every HTTP request at INFO is noise; still visible when debugging.
        logging.getLogger(name).setLevel(
            logging.DEBUG if level == "DEBUG" else noisy_level
        )
