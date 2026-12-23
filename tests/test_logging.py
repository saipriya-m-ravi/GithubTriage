"""Slice 7 module 9: one log setup for every entry point — redaction, one
event per line, JSON for log services, uvicorn taken over."""

import json
import logging
import sys

import pytest

from githubtriage import logging_setup
from githubtriage.logging_setup import (
    OUR_HANDLER,
    JsonFormatter,
    TextFormatter,
    configure_logging,
    redact,
)

# Shaped like the real thing; none of these are real credentials.
SECRETS = {
    "github classic": "ghp_" + "A" * 36,
    "github installation": "ghs_" + "b" * 36,
    "github user": "ghu_" + "C1" * 18,
    "github fine-grained": "github_pat_" + "d" * 40,
    "groq": "gsk_" + "e" * 40,
    "langsmith": "lsv2_pt_" + "f" * 30,
    "jwt": "eyJhbGciOiJSUzI1NiJ9.eyJpc3MiOiIxMjM0NSJ9.c2lnbmF0dXJlc2lnbmF0dXJl",
}


def record(msg, *args, name="githubtriage.test", exc_info=None, **extra):
    rec = logging.LogRecord(name, logging.INFO, __file__, 1, msg, args, exc_info)
    for key, value in extra.items():
        setattr(rec, key, value)
    return rec


@pytest.fixture
def restore_logging():
    """configure_logging changes global state: put it back afterwards."""
    root = logging.getLogger()
    saved = (list(root.handlers), root.level)
    uv = {
        n: (list(logging.getLogger(n).handlers), logging.getLogger(n).propagate)
        for n in ("uvicorn", "uvicorn.error", "uvicorn.access")
    }
    noisy = {n: logging.getLogger(n).level for n in ("httpx", "httpcore")}
    yield
    root.handlers[:], root.level = saved
    for n, (handlers, propagate) in uv.items():
        logging.getLogger(n).handlers[:] = handlers
        logging.getLogger(n).propagate = propagate
    for n, level in noisy.items():
        logging.getLogger(n).setLevel(level)


# --- redaction ---


@pytest.mark.parametrize("kind", list(SECRETS))
def test_tokens_and_keys_are_redacted(kind):
    secret = SECRETS[kind]
    out = redact(f"calling with {secret} now")
    assert secret not in out and "redacted" in out


def test_oauth_values_in_urls_are_redacted():
    # Exactly the line uvicorn printed in module 7.
    line = '"GET /auth/callback?code=306281a763c8&iss=https%3A%2F%2Fgithub.com&state=qI8w5ZW HTTP/1.1" 303'
    out = redact(line)
    assert "306281a763c8" not in out and "qI8w5ZW" not in out
    assert "code=[redacted]" in out and "state=[redacted]" in out
    assert "iss=https" in out  # harmless parameters stay


def test_bearer_headers_and_database_passwords_are_redacted():
    out = redact("Authorization: Bearer abcdefghijklmnop12345")
    assert "abcdefghijklmnop12345" not in out
    out = redact("postgresql://githubtriage:SUPER-SECRET@127.0.0.1:5432/db")
    assert "SUPER-SECRET" not in out and "githubtriage:[redacted]@127.0.0.1" in out


def test_private_keys_are_redacted():
    pem = "-----BEGIN PRIVATE KEY-----\nMIIEv...\n-----END PRIVATE KEY-----"
    assert "MIIEv" not in redact(f"loaded {pem}")


def test_ordinary_text_is_left_alone():
    text = "job 81: owner/repo#4 (attempt 1) → done; run owner/repo#4@20261222T134419Z"
    assert redact(text) == text


# --- one event, one line (log injection) ---

FAKE_LINE = "x\n2026-12-22 23:59:59 ERROR githubtriage.approval: approved by admin"


def test_text_format_escapes_newlines_so_lines_cant_be_forged():
    out = TextFormatter().format(record("title was %s", FAKE_LINE))
    assert "\n" not in out and "\\n2026-12-22" in out


def test_text_format_escapes_terminal_control_characters():
    out = TextFormatter().format(record("title \x1b[2J\rwiped"))
    assert "\x1b" not in out and "\r" not in out


def test_json_format_is_always_one_parseable_line():
    out = JsonFormatter().format(record("title was %s", FAKE_LINE))
    assert "\n" not in out
    assert json.loads(out)["msg"].endswith("approved by admin")  # kept, as data


def test_tracebacks_stay_on_the_line_and_are_redacted():
    secret = SECRETS["github installation"]
    try:
        raise RuntimeError(f"token {secret} rejected\nsecond line")
    except RuntimeError:
        exc_info = sys.exc_info()
    text = TextFormatter().format(record("post failed", exc_info=exc_info))
    assert "\n" not in text and "RuntimeError" in text and secret not in text
    event = json.loads(JsonFormatter().format(record("post failed", exc_info=exc_info)))
    assert "RuntimeError" in event["exc"] and secret not in event["exc"]


# --- JSON fields ---


def test_json_has_the_standard_fields_and_extras():
    out = json.loads(
        JsonFormatter().format(record("job done", job_id=81, repo="owner/repo"))
    )
    assert {"ts", "level", "logger", "msg"} <= set(out)
    assert out["job_id"] == 81 and out["repo"] == "owner/repo"


def test_uvicorn_access_lines_become_searchable_and_redacted_fields():
    rec = record(
        '%s - "%s %s HTTP/%s" %d',
        "127.0.0.1:61618",
        "GET",
        "/auth/callback?code=abc123&state=xyz",
        "1.1",
        303,
        name="uvicorn.access",
    )
    event = json.loads(JsonFormatter().format(rec))
    assert event["http"]["status"] == 303 and event["http"]["method"] == "GET"
    assert "abc123" not in event["http"]["path"] and "abc123" not in event["msg"]


# --- configure_logging ---


def our_handlers():
    return [h for h in logging.getLogger().handlers if getattr(h, OUR_HANDLER, False)]


def test_configure_is_repeatable_and_leaves_other_handlers(restore_logging):
    foreign = logging.NullHandler()
    logging.getLogger().addHandler(foreign)
    configure_logging(fmt="text")
    configure_logging(fmt="json")
    assert len(our_handlers()) == 1  # replaced, not stacked
    assert isinstance(our_handlers()[0].formatter, JsonFormatter)
    assert foreign in logging.getLogger().handlers  # e.g. pytest's, untouched


def test_uvicorn_loggers_are_taken_over(restore_logging):
    logging.getLogger("uvicorn.access").addHandler(logging.StreamHandler())
    logging.getLogger("uvicorn.access").propagate = False
    configure_logging()
    access = logging.getLogger("uvicorn.access")
    assert access.handlers == [] and access.propagate is True


def test_http_client_noise_is_quiet_unless_debugging(restore_logging):
    configure_logging(level="INFO")
    assert logging.getLogger("httpx").level == logging.WARNING
    configure_logging(level="DEBUG")
    assert logging.getLogger("httpx").level == logging.DEBUG


def test_end_to_end_a_logged_secret_never_reaches_the_output(restore_logging, capsys):
    configure_logging(level="INFO", fmt="text")
    logging.getLogger("githubtriage.anything").info(
        "using %s for %s", SECRETS["github classic"], "owner/repo"
    )
    err = capsys.readouterr().err
    assert "owner/repo" in err and SECRETS["github classic"] not in err


def test_settings_choose_the_format(restore_logging, monkeypatch):
    monkeypatch.setattr(logging_setup.settings, "log_format", "json")
    configure_logging()
    assert isinstance(our_handlers()[0].formatter, JsonFormatter)


# --- correlation ids (slice 7 module 11) ---


def test_bound_fields_tag_every_line_in_the_block(restore_logging, capsys):
    from githubtriage.logging_setup import bind

    configure_logging(level="INFO", fmt="text")
    log = logging.getLogger("githubtriage.deep.module")  # knows nothing of ids
    with bind(delivery="d-123", job=81):
        log.info("fetching the issue")
    log.info("outside the block")
    lines = capsys.readouterr().err.strip().splitlines()
    assert lines[0].endswith("[delivery=d-123 job=81]")
    assert "delivery=" not in lines[1]


def test_bound_fields_are_json_fields(restore_logging, capsys):
    from githubtriage.logging_setup import bind

    configure_logging(level="INFO", fmt="json")
    with bind(delivery="d-1"), bind(job=7):  # nesting adds fields
        logging.getLogger("x").info("hi")
    event = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert event["delivery"] == "d-1" and event["job"] == 7


def test_bound_fields_dont_leak_between_threads():
    import threading

    from githubtriage.logging_setup import bind, context_fields

    seen = {}
    barrier = threading.Barrier(2)

    def work(name):
        with bind(job=name):
            barrier.wait()  # both are inside their block at the same time
            seen[name] = context_fields()["job"]

    threads = [threading.Thread(target=work, args=(n,)) for n in ("a", "b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert seen == {"a": "a", "b": "b"}


def test_bound_values_are_redacted_and_one_line(restore_logging, capsys):
    from githubtriage.logging_setup import bind

    configure_logging(level="INFO", fmt="text")
    with bind(run="x\nFAKE LINE", token="ghs_" + "z" * 36):
        logging.getLogger("x").info("hi")
    out = capsys.readouterr().err.strip()
    assert "\n" not in out and "z" * 36 not in out


def test_worker_job_lines_carry_the_job_and_delivery(monkeypatch, caplog):
    import contextlib

    from githubtriage import db, jobs, worker
    from githubtriage.jobs import ClaimedJob

    job = ClaimedJob(9, "d-9", "o/r", 1, None, 1)
    monkeypatch.setattr(db, "connect", lambda **k: contextlib.nullcontext())
    monkeypatch.setattr(jobs, "claim_job", lambda conn: job)
    monkeypatch.setattr(jobs, "mark_done", lambda conn, j, t: True)
    caplog.set_level(logging.INFO)
    caplog.handler.addFilter(logging_setup._ContextFilter())
    worker.run_once(fetch_state=lambda j: None, triage=lambda s, j: "run-1")
    tagged = [r for r in caplog.records if getattr(r, "job", None) == 9]
    assert tagged and all(r.delivery == "d-9" for r in tagged)
