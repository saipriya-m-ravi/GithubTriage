"""Shared test fixtures. pytest loads this file automatically for every test in tests/."""

import pytest

from githubtriage.config import settings

LANGSMITH_VARS = ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT")


@pytest.fixture(autouse=True)
def no_tracing(monkeypatch):
    """Every test runs with tracing off, so tests never upload traces.

    delenv first so monkeypatch records the original values and restores them
    after the test, even if code under test writes to os.environ.
    """
    for var in LANGSMITH_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(settings, "langsmith_tracing", False)


@pytest.fixture(autouse=True)
def default_github_settings(monkeypatch):
    """Every test starts from the safe GitHub defaults, whatever is in .env
    (e.g. POST_MODE=github there must not make tests try to post).
    Tests that need GitHub mode switch it on themselves."""
    monkeypatch.setattr(settings, "post_mode", "outbox")
    monkeypatch.setattr(settings, "post_allowed_repos", [])
    monkeypatch.setattr(settings, "github_token", None)
    monkeypatch.setattr(settings, "github_api_url", "https://api.github.com")
    monkeypatch.setattr(settings, "github_webhook_secret", None)
    # The real App in .env must never be used by tests (found when tests made
    # real, read-only GitHub calls through it). Tests of the App fake it.
    monkeypatch.setattr(settings, "github_app_id", None)
    monkeypatch.setattr(settings, "github_app_private_key_path", None)
    from githubtriage import github_identity

    monkeypatch.setattr(github_identity, "_app", None)
    # Tests use the local SQLite checkpointer (in the per-test data dir),
    # whatever .env says; Postgres checkpoint tests opt in themselves.
    monkeypatch.setattr(settings, "checkpointer", "sqlite")
    monkeypatch.setattr(settings, "demo_enabled", False)  # demo tests switch it on


@pytest.fixture(autouse=True)
def default_prompt_versions(monkeypatch):
    """Tests run the default (live) prompt, whatever .env selects for experiments."""
    monkeypatch.setattr(settings, "classify_prompt_version", "classify-v1")
    monkeypatch.setattr(settings, "completeness_prompt_version", "completeness-v1")
    monkeypatch.setattr(settings, "duplicates_prompt_version", "duplicates-v1")


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch):
    """No test reaches the internet. Fakes use httpx.MockTransport, which never
    touches HTTPTransport; anything that does is a leak and fails loudly.
    Added after two leaks in one module (slice 7 module 7): the real GitHub App
    from .env, and a client patched in one module but not the other."""
    import httpx

    def refuse(self, request):
        raise AssertionError(f"a test made a real HTTP request: {request.url.host}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)


@pytest.fixture(autouse=True)
def no_real_sandbox(monkeypatch):
    """No test starts a real container by accident (slow, needs Docker). The
    sandbox's own probes (tests/test_sandbox.py, GITHUBTRIAGE_SANDBOX_TESTS=1)
    put the real Popen back themselves."""
    from githubtriage import sandbox

    def refuse(*args, **kwargs):
        raise AssertionError("a test tried to start a real sandbox container")

    monkeypatch.setattr(sandbox, "_start", refuse)


@pytest.fixture(autouse=True)
def kill_switch_off(monkeypatch):
    """The kill switch reads the real database (DATABASE_URL from .env): tests
    would quietly depend on Docker running, and fail as "paused" without it.
    Off by default; tests/test_kill_switch.py tests the real thing."""
    from githubtriage import kill_switch

    monkeypatch.setattr(
        kill_switch, "pause_state", lambda: kill_switch.PauseState(False)
    )


@pytest.fixture(autouse=True)
def no_real_job_queue(monkeypatch):
    """The service's default queue writes to the real database. A test must
    pass its own fake; reaching the real one fails loudly instead of leaving
    rows behind (it happened once: an empty fake counted as "no queue given").
    Queue tests call githubtriage.jobs directly, inside a rolled-back transaction."""
    from githubtriage.service import app as service_app

    def refuse(job):
        raise AssertionError("a test reached the real job queue")

    monkeypatch.setattr(service_app, "enqueue_job", refuse)


@pytest.fixture(autouse=True)
def duplicates_off(monkeypatch):
    """R2 off by default: tests never touch a real database or load the
    embedding model. Tests of R2 switch it on and fake Stage 1."""
    monkeypatch.setattr(settings, "duplicates_enabled", False)


@pytest.fixture(autouse=True)
def repro_off(monkeypatch):
    """R4 off by default (slice 8): it needs Docker and LLM calls. Tests of R4
    switch it on and fake the agent."""
    monkeypatch.setattr(settings, "repro_enabled", False)
    monkeypatch.setattr(settings, "repro_repos", ["pydantic/pydantic"])


@pytest.fixture(autouse=True)
def docs_answers_off(monkeypatch):
    """R5 off by default, for the same reason. Tests of R5 switch it on and
    fake the docs search."""
    monkeypatch.setattr(settings, "docs_answers_enabled", False)


@pytest.fixture(autouse=True)
def isolated_data_dir(monkeypatch, tmp_path):
    """Every test gets its own empty data dir (checkpoints, outbox).

    Tests never read or write the real .githubtriage folder, and can't see each
    other's files. Returns the path so tests can inspect what was written.
    """
    data_dir = tmp_path / "data"
    monkeypatch.setattr(settings, "data_dir", data_dir)
    return data_dir


class FakeStructured:
    """Stands in for llm.with_structured_output(...): returns a result or raises.
    `results`: one per call, in order (for retries); the last one repeats."""

    def __init__(self, result=None, error=None, results=None):
        self.results = list(results) if results else [result]
        self.error = error
        self.calls = []  # every `messages` list passed to invoke()

    def invoke(self, messages, config=None):
        self.calls.append(messages)
        if self.error:
            raise self.error
        return self.results[min(len(self.calls), len(self.results)) - 1]


class FakeChatModel:
    """Stands in for ChatGroq: returns the fake registered for each output schema."""

    def __init__(self, by_schema):
        self.by_schema = by_schema

    def with_structured_output(self, schema, **kwargs):
        if schema not in self.by_schema:
            # Surfaces unexpected LLM calls (e.g. a node that should have been skipped).
            raise AssertionError(f"unexpected LLM call for {schema.__name__}")
        return self.by_schema[schema]


# Every module that calls the LLM. Patch where the name is USED, not where it's
# defined (llm.py): each module holds its own reference after `from ... import`.
LLM_USERS = (
    "githubtriage.nodes.classify.get_chat_groq_model",
    "githubtriage.nodes.completeness.get_chat_groq_model",
    "githubtriage.nodes.duplicates.get_chat_groq_model",
    "githubtriage.nodes.answer.get_chat_groq_model",
    "githubtriage.evaluation.answer_judge.get_judge_model",
)


@pytest.fixture
def use_fake_llm(monkeypatch):
    """Install fake LLM responses, one per output schema; returns the fake.

    use_fake_llm(result=Classification(...))                  # classify returns this
    use_fake_llm(result=Completeness(...))                    # completeness returns this
    use_fake_llm(error=RuntimeError("x"))                     # classify raises
    use_fake_llm(error=RuntimeError("x"), schema=Completeness)  # completeness raises
    Calls accumulate within a test, so classify and completeness can both be faked.
    """
    from githubtriage.models import Classification

    by_schema = {}
    for target in LLM_USERS:
        monkeypatch.setattr(target, lambda: FakeChatModel(by_schema))

    def install(result=None, error=None, schema=None, results=None):
        schema = schema or (type(result) if result is not None else Classification)
        structured = FakeStructured(result=result, error=error, results=results)
        by_schema[schema] = structured
        return structured

    return install
