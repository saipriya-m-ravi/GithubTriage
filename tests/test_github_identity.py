"""Slice 7 module 7: who the app posts as — the App's bot, else the token's owner."""

import pytest
from pydantic import SecretStr

from githubtriage import github_identity
from githubtriage.config import settings
from githubtriage.github_identity import identity_for
from githubtriage.nodes.post import PostNotAllowedError


@pytest.fixture(autouse=True)
def no_app(monkeypatch):
    monkeypatch.setattr(settings, "github_app_id", None)
    monkeypatch.setattr(settings, "github_app_private_key_path", None)
    monkeypatch.setattr(github_identity, "_app", None)


class FakeApp:
    def __init__(self):
        self.asked = []

    def token_for(self, repo, *, installation_id=None):
        self.asked.append(repo)
        return SecretStr("ghs_installation")

    def bot_login(self):
        return "saipriya-githubtriage[bot]"


def test_app_configured_posts_as_the_bot_with_a_repo_token(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "github_app_id", "1")
    monkeypatch.setattr(settings, "github_app_private_key_path", tmp_path / "k.pem")
    # Even with a personal token present, the App wins.
    monkeypatch.setattr(settings, "github_token", SecretStr("ghp_personal"))
    fake = FakeApp()
    monkeypatch.setattr(github_identity, "github_app", lambda: fake)

    who = identity_for("owner/repo")

    assert (who.kind, who.login) == ("app", "saipriya-githubtriage[bot]")
    assert who.token.get_secret_value() == "ghs_installation"
    assert fake.asked == ["owner/repo"]  # narrowed to this repo


def test_without_the_app_the_personal_token_and_its_owner(monkeypatch):
    monkeypatch.setattr(settings, "github_token", SecretStr("ghp_personal"))

    class Client:
        def __init__(self, token, url):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get_authenticated_login(self):
            return "maintainer1"

    monkeypatch.setattr(github_identity, "GitHubClient", Client)
    who = identity_for("owner/repo")
    assert (who.kind, who.login) == ("token", "maintainer1")


def test_nothing_configured_is_anonymous():
    who = identity_for("owner/repo")
    assert (who.kind, who.login, who.token) == ("anonymous", None, None)


def test_anonymous_never_posts(monkeypatch):
    from datetime import UTC, datetime

    from githubtriage.models import Decision, Issue, TriageState
    from githubtriage.nodes import post as post_node

    monkeypatch.setattr(settings, "post_mode", "github")
    monkeypatch.setattr(settings, "post_allowed_repos", ["owner/repo"])
    state = TriageState(
        repo="owner/repo",
        issue_number=7,
        issue=Issue(title="t", body="b", author="a", updated_at=datetime.now(UTC)),
        draft="hello",
        decision=Decision(action="approve", approver="m", decided_at=datetime.now(UTC)),
    )
    config = {"configurable": {"thread_id": "owner/repo#7@20261222T000000.000000Z"}}
    with pytest.raises(PostNotAllowedError, match="no GitHub identity"):
        post_node.post(state, config)
