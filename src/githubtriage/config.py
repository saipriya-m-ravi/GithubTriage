from pathlib import Path
from typing import Annotated, Literal

from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from githubtriage.repo_names import REPO_PATTERN


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Required: the app can't classify without an LLM.
    groq_api_key: SecretStr
    groq_model: str
    # Only for reasoning models (e.g. gpt-oss: "low" / "medium" / "high").
    # None = don't send the parameter; the model uses its own default.
    groq_reasoning_effort: str | None = None
    # Eval judge only (slice 6): another model family than groq_model (DESIGN R5).
    judge_model: str = "qwen/qwen3.8-27b"
    # Which R1 prompt is live (a feature flag): experiments run with a new
    # version in the eval; production switches only after it has won.
    classify_prompt_version: Literal["classify-v1", "classify-v2", "classify-v3"] = (
        "classify-v1"
    )
    completeness_prompt_version: Literal["completeness-v1", "completeness-v2"] = (
        "completeness-v1"
    )
    # R2 Stage 2 (2026-12-25): v2 must quote the shared defect from both issues;
    # code checks the quotes. Stays v1 until v2 passes its pre-registered rule.
    duplicates_prompt_version: Literal["duplicates-v1", "duplicates-v2"] = (
        "duplicates-v1"
    )

    # Logging (slice 7 module 9): "text" for a terminal, "json" for a log
    # service (one event per line). Secrets are redacted either way.
    log_level: str = "INFO"
    log_format: Literal["text", "json"] = "text"

    # Optional: tracing sends data to a third party, so it is off unless enabled.
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "githubtriage-dev"

    # Local working data: paused runs (checkpoints) and the outbox of "posted"
    # comments. Relative paths resolve from the directory you run the CLI in.
    data_dir: Path = Path(".githubtriage")
    # The embedding model's files. Unset: DATA_DIR/models. The Docker image
    # sets /opt/models, where the build baked the pinned files in (module 10).
    model_dir: Path | None = None
    # MCP server: triage runs allowed per server process (each costs LLM calls).
    mcp_triage_limit: int = 10
    # Where paused runs live (slice 7 module 6). "sqlite": a local file — one
    # machine, fine for the CLI. "postgres": the shared database (DATABASE_URL),
    # so the worker, the CLI and the approval page see the same runs from any
    # process or machine. Use the SAME value everywhere you run the app.
    checkpointer: Literal["sqlite", "postgres"] = "sqlite"

    # GitHub. The token is optional overall (triaging a local file doesn't need it)
    # but required by the commands that call GitHub — they check when they run.
    github_token: SecretStr | None = None
    github_api_url: str = "https://api.github.com"  # GitHub Enterprise, or tests
    # Postgres + pgvector for the duplicate finder (slice 5). Optional overall —
    # only R2 needs it — and a secret: the URL contains the password.
    database_url: SecretStr | None = None
    # R2 in the graph. Off → triage runs without it (no DB, no extra LLM call).
    duplicates_enabled: bool = True
    # R5 docs answers for `question` issues (maintainer-only). Off → no docs
    # search, no extra LLM call. Needs the docs index (index_docs.py).
    docs_answers_enabled: bool = True
    # Web service (slice 7): shared secret GitHub signs webhook deliveries with.
    # Unset → /webhook refuses everything (fail closed), it never skips the check.
    github_webhook_secret: SecretStr | None = None
    # GitHub App identity (slice 7 module 3): the service acts as `<app>[bot]`.
    # App ID from the App's settings page; the private key is a .pem file GitHub
    # generates — keep it OUTSIDE the repository.
    github_app_id: str | None = None
    github_app_private_key_path: Path | None = None
    # Approval page login (slice 7 module 7): "Log in with GitHub" through the
    # same App (its Client ID + a client secret from the App's settings).
    github_app_client_id: str | None = None
    github_app_client_secret: SecretStr | None = None
    github_web_url: str = "https://github.com"  # where the login page lives
    # Signs the session cookie: anyone who knows it can forge a login. Long and
    # random; changing it logs everyone out.
    session_secret: SecretStr | None = None
    # How the approval page is reached from a browser; GitHub sends people back
    # to <this>/auth/callback after login. https → the cookie is Secure.
    public_url: str = "http://127.0.0.1:8000"
    # Public demo page (slice 7 module 8): anyone can run the pipeline on
    # pasted text. Off unless switched on — every run costs LLM calls.
    demo_enabled: bool = False
    demo_daily_runs: int = 100  # for everyone together, per UTC day
    demo_runs_per_visitor: int = 5  # per visitor (IP address) per hour
    demo_max_concurrent: int = 2  # demo runs at the same moment
    # Reproduction sandbox (slice 8): the image built from sandbox/Dockerfile.
    # Its tag names the one pydantic version inside it.
    sandbox_image: str = "githubtriage-sandbox:pydantic-2.14.4"
    # R4 in the graph. Off by default: it needs Docker and costs LLM calls.
    repro_enabled: bool = False
    # Repos whose bugs the sandbox can meaningfully reproduce: the image holds
    # pydantic, so another project's snippet would run against the wrong
    # library. Comma-separated in .env.
    repro_repos: Annotated[list[str], NoDecode] = ["pydantic/pydantic"]
    # Where approved replies go. "outbox" (default) never touches GitHub; posting
    # publicly has to be switched on deliberately.
    post_mode: Literal["outbox", "github"] = "outbox"
    # Repositories the bot may post to, even in "github" mode — anything else is
    # refused. Comma-separated in .env: POST_ALLOWED_REPOS=owner/repo,owner/other
    post_allowed_repos: Annotated[list[str], NoDecode] = []

    @field_validator("post_allowed_repos", "repro_repos", mode="before")
    @classmethod
    def split_repo_list(cls, value):
        # NoDecode: read the env value as a plain string instead of JSON,
        # so the comma-separated form above works.
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    @field_validator("post_allowed_repos", "repro_repos")
    @classmethod
    def repos_are_owner_slash_name(cls, repos: list[str], info) -> list[str]:
        for repo in repos:
            if not REPO_PATTERN.fullmatch(repo):
                raise ValueError(
                    f"invalid repository in {info.field_name.upper()}: {repo!r}"
                )
        # GitHub repository names are case-insensitive; compare in lower case.
        return [repo.lower() for repo in repos]

    @model_validator(mode="after")
    def github_mode_is_fully_configured(self) -> "Settings":
        # Fail at startup for settings that are wrong whatever command runs.
        if self.post_mode == "github":
            if self.github_token is None or not self.github_token.get_secret_value():
                raise ValueError("POST_MODE=github needs GITHUB_TOKEN")
            if not self.post_allowed_repos:
                raise ValueError(
                    "POST_MODE=github needs POST_ALLOWED_REPOS (no repo would be allowed)"
                )
        return self

    @property
    def checkpoint_path(self) -> Path:
        return self.data_dir / "checkpoints.sqlite"

    @property
    def outbox_dir(self) -> Path:
        return self.data_dir / "outbox"


settings = Settings()
