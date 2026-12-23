"""GitHub App authentication (slice 7 module 3): the service's own identity.

Two kinds of credential, two steps:

1. App JWT — proves "I am the App". Signed with the App's private key (RS256),
   valid at most 10 minutes, and good ONLY for the /app endpoints. It can't read
   or write any repository.
2. Installation token — "the App, acting on the repos where it is installed".
   Requested with the JWT, valid 1 hour. We narrow every token to one repository
   and to issues + metadata, so a leaked token reaches as little as possible.

Comments made with an installation token are by `<app-slug>[bot]`, a separate
account from any person — which is what "ignore the bot's own events" needs.

The private key is read from a file and never logged or put in an error.
"""

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import httpx
import jwt
from pydantic import SecretStr

from githubtriage.config import Settings
from githubtriage.github_client import GitHubClient
from githubtriage.repo_names import validate_repo

logger = logging.getLogger(__name__)

# GitHub rejects a JWT that expires more than 10 minutes ahead. 9 minutes leaves
# room for our clock running a little fast.
JWT_LIFETIME_SECONDS = 9 * 60
# Backdate the start: if our clock is a little behind GitHub's, a JWT "issued
# in the future" would be rejected.
JWT_BACKDATE_SECONDS = 60
# Replace a cached token this long before it expires, so a job that starts with
# a token never has it expire half-way through.
TOKEN_REFRESH_MARGIN_SECONDS = 5 * 60
# Least privilege: everything the service does on GitHub.
TOKEN_PERMISSIONS = {"issues": "write", "metadata": "read"}


class AppNotConfigured(RuntimeError):
    """GITHUB_APP_ID / GITHUB_APP_PRIVATE_KEY_PATH missing or unreadable."""


@dataclass(frozen=True)
class AppCredentials:
    app_id: str
    private_key: SecretStr  # PEM text

    def __repr__(self) -> str:  # never print the key, even by accident
        return f"AppCredentials(app_id={self.app_id!r}, private_key=**********)"


def load_app_credentials(settings: Settings) -> AppCredentials:
    if not settings.github_app_id or not settings.github_app_private_key_path:
        raise AppNotConfigured(
            "GITHUB_APP_ID and GITHUB_APP_PRIVATE_KEY_PATH must both be set "
            "(see .env.example, GitHub App section)"
        )
    path = Path(settings.github_app_private_key_path).expanduser()
    try:
        pem = path.read_text(encoding="ascii")
    except (OSError, UnicodeDecodeError) as e:
        # The path is ours to show; the contents never are.
        raise AppNotConfigured(f"cannot read the App private key at {path}") from e
    if "PRIVATE KEY" not in pem:
        raise AppNotConfigured(f"{path} doesn't look like a PEM private key")
    return AppCredentials(app_id=settings.github_app_id, private_key=SecretStr(pem))


def make_app_jwt(credentials: AppCredentials, now: float) -> SecretStr:
    """A short-lived JWT that authenticates as the App (step 1)."""
    issued = int(now) - JWT_BACKDATE_SECONDS
    token = jwt.encode(
        {
            "iat": issued,
            "exp": int(now) + JWT_LIFETIME_SECONDS,
            "iss": credentials.app_id,
        },
        credentials.private_key.get_secret_value(),
        algorithm="RS256",
    )
    return SecretStr(token)


@dataclass
class _CachedToken:
    token: SecretStr
    expires_at: float  # unix seconds


class GitHubApp:
    """Installation tokens per repository, cached until shortly before expiry.

    Thread-safe: the worker (module 5) may ask from several threads at once.

        app = GitHubApp(load_app_credentials(settings), settings.github_api_url)
        with GitHubClient(app.token_for("owner/repo"), settings.github_api_url) as gh:
            gh.create_comment(...)
    """

    def __init__(
        self,
        credentials: AppCredentials,
        base_url: str = "https://api.github.com",
        *,
        transport: httpx.BaseTransport | None = None,  # tests: MockTransport
        clock: Callable[[], float] = time.time,
    ):
        self._credentials = credentials
        self._base_url = base_url
        self._transport = transport
        self._clock = clock
        self._lock = threading.Lock()
        self._tokens: dict[str, _CachedToken] = {}
        self._installations: dict[str, int] = {}
        self._bot_login: str | None = None

    def app_client(self) -> GitHubClient:
        """A client authenticated as the App itself (JWT): only for /app
        endpoints, e.g. the webhook delivery log."""
        return self._as_app()

    def _as_app(self) -> GitHubClient:
        return GitHubClient(
            make_app_jwt(self._credentials, self._clock()),
            self._base_url,
            transport=self._transport,
        )

    def bot_login(self) -> str:
        """The account our comments appear under: `<slug>[bot]`."""
        with self._lock:
            if self._bot_login is None:
                with self._as_app() as gh:
                    self._bot_login = f"{gh.get_app()['slug']}[bot]"
            return self._bot_login

    def token_for(self, repo: str, *, installation_id: int | None = None) -> SecretStr:
        """An installation token for `repo` only, valid for at least 5 more minutes.

        `installation_id` comes with each webhook delivery; without it (e.g. the
        CLI), it is looked up once per repository and cached.
        NotFoundError from GitHub = the App isn't installed on that repository.
        """
        repo = validate_repo(repo).lower()
        with self._lock:
            cached = self._tokens.get(repo)
            if (
                cached
                and cached.expires_at - self._clock() > TOKEN_REFRESH_MARGIN_SECONDS
            ):
                return cached.token
            with self._as_app() as gh:
                if installation_id is None:
                    installation_id = self._installations.get(repo)
                if installation_id is None:
                    installation_id = gh.get_repo_installation(repo)["id"]
                self._installations[repo] = installation_id
                data = gh.create_installation_token(
                    installation_id,
                    repositories=[repo.split("/", 1)[1]],
                    permissions=TOKEN_PERMISSIONS,
                )
            expires = datetime.fromisoformat(data["expires_at"]).timestamp()
            self._tokens[repo] = _CachedToken(SecretStr(data["token"]), expires)
            logger.info(
                "new installation token for %s (expires in %.0f min)",
                repo,
                (expires - self._clock()) / 60,
            )
            return self._tokens[repo].token
