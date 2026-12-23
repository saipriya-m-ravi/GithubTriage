"""Slice 7 module 7: the approval page — login, permission, decisions, and the
web risks (XSS, CSRF, login CSRF, caching, cookies).

GitHub's login endpoints are an httpx.MockTransport; the role check is faked;
approved replies go to the outbox (POST_MODE default), never to GitHub.
"""

import base64
import contextlib
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from test_graph import classified, make_input

from githubtriage.checkpointing import memory_checkpointer, thread_config
from githubtriage.config import settings
from githubtriage.graph import build_graph
from githubtriage.models import TriageState
from githubtriage.nodes.post import outbox_path
from githubtriage.runs import start_run
from githubtriage.service import app as service_app

MAINTAINER = "maint1"
XSS = '<script>alert("x")</script>'


class FakeGitHubLogin:
    """github.com/login/oauth/access_token + api.github.com/user."""

    def __init__(self, login=MAINTAINER, account_type="User", fail=False):
        self.login, self.type, self.fail = login, account_type, fail
        self.requests = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == "/login/oauth/access_token":
            if self.fail:
                return httpx.Response(200, json={"error": "bad_verification_code"})
            return httpx.Response(200, json={"access_token": "ghu_USERTOKEN"})
        if request.url.path == "/user":
            return httpx.Response(200, json={"login": self.login, "type": self.type})
        return httpx.Response(404)


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setattr(settings, "github_app_client_id", "Iv1.client")
    monkeypatch.setattr(settings, "github_app_client_secret", SecretStr("csecret"))
    monkeypatch.setattr(settings, "session_secret", SecretStr("s" * 40))
    monkeypatch.setattr(settings, "public_url", "http://127.0.0.1:8000")


@pytest.fixture
def roles(monkeypatch):
    """(repo, login) pairs allowed to approve; everything else is refused."""
    allowed = {("owner/repo", MAINTAINER)}
    monkeypatch.setattr(
        "githubtriage.service.approval.can_approve",
        lambda repo, login: (repo, login) in allowed,
    )
    return allowed


@pytest.fixture
def draft(use_fake_llm):
    """A real run of the real graph, paused for approval, in a memory saver."""
    use_fake_llm(result=classified("question"))
    saver = memory_checkpointer()
    graph = build_graph(checkpointer=saver)
    state = make_input(title=f"How do I {XSS}?")
    thread, _, _ = start_run(graph, saver, state, source="test")
    return saver, graph, thread


@pytest.fixture
def gh_login():
    return FakeGitHubLogin()


@pytest.fixture
def client(configured, roles, draft, gh_login):
    saver, _, thread = draft
    app = service_app.create_app(
        enqueue=lambda job: True,
        checkpointer_factory=lambda: contextlib.nullcontext(saver),
        list_recent_runs=lambda: [thread],
        github_transport=httpx.MockTransport(gh_login.handler),
    )
    with TestClient(app, follow_redirects=False) as c:
        yield c


def log_in(client):
    start = client.get("/login")
    assert start.status_code == 303
    state = parse_qs(urlparse(start.headers["location"]).query)["state"][0]
    return client.get(f"/auth/callback?code=abc&state={state}")


def csrf_of(client, thread):
    page = client.get("/run", params={"id": thread}).text
    marker = 'name="csrf" value="'
    return page.split(marker, 1)[1].split('"', 1)[0]


def decide(client, thread, action, **fields):
    data = {"id": thread, "action": action, "csrf": csrf_of(client, thread), **fields}
    return client.post("/run/decide", data=data)


def saved(draft) -> TriageState:
    _, graph, thread = draft
    return TriageState.model_validate(graph.get_state(thread_config(thread)).values)


def still_waiting(draft) -> bool:
    _, graph, thread = draft
    return graph.get_state(thread_config(thread)).next == ("approval",)


# --- login ---


def test_logged_out_sees_only_the_login_link(client, draft):
    page = client.get("/")
    assert "Log in with GitHub" in page.text
    assert "How do I" not in page.text
    assert client.get("/run", params={"id": draft[2]}).status_code == 303


def test_login_redirects_to_github_with_a_state(client):
    r = client.get("/login")
    url = urlparse(r.headers["location"])
    query = parse_qs(url.query)
    assert url.netloc == "github.com" and url.path == "/login/oauth/authorize"
    assert query["client_id"] == ["Iv1.client"]
    assert query["redirect_uri"] == ["http://127.0.0.1:8000/auth/callback"]
    assert len(query["state"][0]) >= 32


def test_login_completes_and_lists_the_draft(client):
    assert log_in(client).headers["location"] == "/"
    page = client.get("/")
    assert MAINTAINER in page.text
    assert "owner/repo#" in page.text


def test_callback_with_a_wrong_state_is_refused(client, gh_login):
    client.get("/login")
    r = client.get("/auth/callback?code=abc&state=forged")
    assert r.headers["location"] == "/?error=login_failed"
    assert gh_login.requests == []  # the code was never even exchanged
    assert "Log in with GitHub" in client.get("/").text


def test_callback_without_starting_login_is_refused(client):
    r = client.get("/auth/callback?code=abc&state=anything")
    assert r.headers["location"] == "/?error=login_failed"


def test_bad_code_from_github_is_refused(client, gh_login):
    gh_login.fail = True
    assert log_in(client).headers["location"] == "/?error=login_failed"


def test_bot_accounts_cannot_log_in(client, gh_login):
    gh_login.type = "Bot"
    assert log_in(client).headers["location"] == "/?error=login_failed"


def test_the_users_token_is_never_kept(client):
    log_in(client)
    cookie = client.cookies["githubtriage_session"]
    payload = base64.b64decode(cookie.split(".")[0] + "==")
    assert b"ghu_" not in payload  # only the login name is in the session
    assert MAINTAINER.encode() in payload


def test_login_not_configured_says_so(roles, draft, monkeypatch):
    monkeypatch.setattr(settings, "github_app_client_id", None)
    saver = draft[0]
    app = service_app.create_app(
        enqueue=lambda job: True,
        checkpointer_factory=lambda: contextlib.nullcontext(saver),
        list_recent_runs=list,
    )
    with TestClient(app, follow_redirects=False) as c:
        assert c.get("/login").headers["location"] == "/?error=login_not_configured"


def test_logout_needs_the_csrf_token(client, draft):
    log_in(client)
    client.post("/logout", data={"csrf": "wrong"})
    assert MAINTAINER in client.get("/").text  # still logged in
    client.post("/logout", data={"csrf": csrf_of(client, draft[2])})
    assert "Log in with GitHub" in client.get("/").text


# --- permission ---


def test_people_without_a_role_see_no_drafts(client, roles):
    roles.clear()
    log_in(client)
    assert "Nothing is waiting for you" in client.get("/").text


def test_people_without_a_role_cant_open_or_decide(client, roles, draft):
    log_in(client)
    csrf = csrf_of(client, draft[2])
    roles.clear()  # the maintainer was removed after loading the page
    assert client.get("/run", params={"id": draft[2]}).status_code == 403
    r = client.post(
        "/run/decide", data={"id": draft[2], "action": "approve", "csrf": csrf}
    )
    assert r.status_code == 403
    assert still_waiting(draft)


# --- decisions ---


def test_approve_posts_the_draft_and_records_who(client, draft):
    log_in(client)
    r = decide(client, draft[2], "approve")
    assert r.status_code == 200 and "Posted" in r.text
    state = saved(draft)
    assert state.decision.approver == MAINTAINER  # the GitHub login
    assert outbox_path(draft[2]).exists()


def test_edit_posts_the_maintainers_text(client, draft):
    log_in(client)
    decide(client, draft[2], "edit", edited_body="My own reply.")
    assert "My own reply." in outbox_path(draft[2]).read_text(encoding="utf-8")
    assert saved(draft).decision.action == "edit"


def test_empty_edit_is_refused_and_nothing_changes(client, draft):
    log_in(client)
    assert decide(client, draft[2], "edit", edited_body="   ").status_code == 400
    assert still_waiting(draft)


def test_overlong_edit_is_refused(client, draft):
    log_in(client)
    r = decide(client, draft[2], "edit", edited_body="x" * 60_001)
    assert r.status_code == 400
    assert still_waiting(draft)


def test_reject_posts_nothing_and_keeps_the_reason(client, draft):
    log_in(client)
    r = decide(client, draft[2], "reject", reason="not helpful")
    assert "Rejected" in r.text
    assert saved(draft).decision.reason == "not helpful"
    assert not outbox_path(draft[2]).exists()


def test_a_person_cannot_send_the_systems_cancel(client, draft):
    log_in(client)
    assert decide(client, draft[2], "cancel").status_code == 400
    assert still_waiting(draft)


def test_deciding_twice_is_refused(client, draft):
    log_in(client)
    csrf = csrf_of(client, draft[2])
    decide(client, draft[2], "approve")
    r = client.post(
        "/run/decide", data={"id": draft[2], "action": "approve", "csrf": csrf}
    )
    assert r.status_code == 409


# --- web risks ---


def test_untrusted_text_is_escaped_not_run(client, draft):
    log_in(client)
    page = client.get("/run", params={"id": draft[2]}).text
    assert XSS not in page
    assert "&lt;script&gt;" in page
    assert "&lt;script&gt;" in client.get("/").text


def test_decision_without_the_csrf_token_is_refused(client, draft):
    log_in(client)
    for token in ("", "forged"):
        r = client.post(
            "/run/decide", data={"id": draft[2], "action": "approve", "csrf": token}
        )
        assert r.status_code == 403
    assert still_waiting(draft)


def test_pages_forbid_scripts_and_caching(client):
    r = client.get("/")
    csp = r.headers["content-security-policy"]
    assert "default-src 'none'" in csp and "script-src" not in csp
    assert "frame-ancestors 'none'" in csp
    assert r.headers["cache-control"] == "no-store"
    assert r.headers["referrer-policy"] == "no-referrer"
    assert r.headers["x-content-type-options"] == "nosniff"


def test_session_cookie_is_httponly_and_samesite(client):
    log_in(client)
    set_cookie = client.get("/login").headers.get("set-cookie", "").lower()
    assert "httponly" in set_cookie and "samesite=lax" in set_cookie


def test_bad_run_id_is_not_found(client):
    log_in(client)
    assert client.get("/run", params={"id": "../../etc"}).status_code == 404


def test_stylesheet_is_served_from_our_origin(client):
    r = client.get("/static/style.css")
    assert r.status_code == 200 and "text/css" in r.headers["content-type"]


def test_draft_page_shows_what_produced_it(client, draft):
    log_in(client)
    page = client.get("/run", params={"id": draft[2]}).text
    assert "classify-v1" in page and "via test" in page
