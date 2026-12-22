"""Who the app acts as on GitHub when it posts (slice 7 module 7).

    who = identity_for("owner/repo")
    with GitHubClient(who.token, settings.github_api_url) as gh: ...
    # comments by `who.login` carrying our marker are ours

- GitHub App configured (GITHUB_APP_ID + key): an installation token narrowed
  to that repo, and the bot account `<app>[bot]`. The bot is a separate account
  from every person, so a maintainer's own comment is never mistaken for ours.
- Otherwise: the personal token (GITHUB_TOKEN) and its owner — the slice 4
  set-up, still fine for local CLI use. Without either, there's no identity
  (login None): reading public issues works, posting doesn't.
"""

import threading
from dataclasses import dataclass

from pydantic import SecretStr

from githubtriage.config import settings
from githubtriage.github_app import GitHubApp, load_app_credentials
from githubtriage.github_client import GitHubClient

_app: GitHubApp | None = None
_app_lock = threading.Lock()


@dataclass(frozen=True)
class Identity:
    token: SecretStr | None
    login: str | None  # whose marked comments count as ours; None = anonymous
    kind: str  # "app" | "token" | "anonymous" — for logs and the approval page


def app_configured() -> bool:
    return bool(settings.github_app_id and settings.github_app_private_key_path)


def github_app() -> GitHubApp:
    """One GitHubApp per process, so its token cache is shared by every post."""
    global _app
    with _app_lock:
        if _app is None:
            _app = GitHubApp(load_app_credentials(settings), settings.github_api_url)
        return _app


def identity_for(repo: str) -> Identity:
    if app_configured():
        app = github_app()
        return Identity(app.token_for(repo), app.bot_login(), "app")
    token = settings.github_token
    if token is not None and token.get_secret_value():
        with GitHubClient(token, settings.github_api_url) as gh:
            return Identity(token, gh.get_authenticated_login(), "token")
    return Identity(None, None, "anonymous")
