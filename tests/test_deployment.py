"""The service image and compose file (slice 7 module 10).

These read the files, they don't build anything: each test pins one rule
whose breaking wouldn't show up anywhere else until it was too late (a
secret in a pushed image, the database port on the network). The live check
— build, run, health, worker login — is in DESIGN / the slice notes.
"""

import re
from pathlib import Path

import pytest

from githubtriage import model_files

ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
DOCKERIGNORE = (ROOT / ".dockerignore").read_text(encoding="utf-8")
yaml = pytest.importorskip("yaml")
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
APP_SERVICES = ("migrate", "service", "worker")


def _rules(text: str) -> list[str]:
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def _instructions(keyword: str) -> list[str]:
    """Whole instructions: a line ending in `\\` continues on the next one
    (else a secret on the 2nd line of a multi-line ENV would go unchecked)."""
    joined = re.sub(r"\\\n\s*", " ", DOCKERFILE)
    return [line for line in _rules(joined) if line.upper().startswith(keyword + " ")]


# --- .dockerignore: an allowlist --------------------------------------------


def test_dockerignore_is_an_allowlist():
    rules = _rules(DOCKERIGNORE)
    assert rules[0] == "*"  # everything out first
    let_in = {r for r in rules if r.startswith("!")}
    assert let_in == {"!pyproject.toml", "!uv.lock", "!README.md", "!src/"}


@pytest.mark.parametrize("pattern", ["**/.env", "**/.env.*", "**/*.pem"])
def test_secrets_stay_out_even_inside_src(pattern):
    assert pattern in _rules(DOCKERIGNORE)


# --- Dockerfile ---------------------------------------------------------------


def test_every_base_image_is_pinned_by_digest():
    images = [line.split()[1] for line in _instructions("FROM")]
    images += re.findall(r"--from=(\S+@\S+|\S+:\S+)", DOCKERFILE)
    images = [i for i in images if i != "build"]
    assert images, "no images found"
    for image in images:
        assert re.search(r"@sha256:[0-9a-f]{64}$", image), image


def test_runs_as_a_non_root_user():
    users = _instructions("USER")
    assert users, "no USER: the container would run as root"
    assert users[-1].split()[1] not in ("0", "root")


def test_dependencies_come_from_the_lock_file_only():
    syncs = [line for line in _rules(DOCKERFILE) if "uv sync" in line]
    assert syncs and all("--frozen" in s and "--no-dev" in s for s in syncs)


def test_no_secret_in_the_image_definition():
    # ENV/ARG values are stored in the image's metadata: readable by anyone.
    for line in _instructions("ENV") + _instructions("ARG"):
        assert not re.search(r"KEY|TOKEN|SECRET|PASSWORD", line, re.IGNORECASE), line
    assert "COPY . " not in DOCKERFILE  # only named paths


def test_model_is_baked_in_and_the_container_stays_offline():
    assert "githubtriage.model_files /opt/models" in DOCKERFILE
    assert "MODEL_DIR=/opt/models" in DOCKERFILE
    assert "HF_HUB_OFFLINE=1" in DOCKERFILE


# --- compose -----------------------------------------------------------------


def test_app_services_are_behind_a_profile():
    # `docker compose up -d` must keep starting only the database.
    services = COMPOSE["services"]
    assert "profiles" not in services["db"]
    for name in APP_SERVICES:
        assert services[name]["profiles"] == ["app"], name


def test_published_ports_are_local_only():
    for name, service in COMPOSE["services"].items():
        for port in service.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), (name, port)


def test_container_overrides():
    for name in APP_SERVICES:
        env = COMPOSE["services"][name]["environment"]
        assert "@db:5432/" in env["DATABASE_URL"], name
        assert env["CHECKPOINTER"] == "postgres", name
        assert env["REPRO_ENABLED"] == "false", name
        assert env["GITHUB_APP_PRIVATE_KEY_PATH"].startswith("/run/secrets/"), name


def test_no_docker_socket_is_mounted():
    # The socket is root on the host — the reason R4 is off in containers.
    for name, service in COMPOSE["services"].items():
        for volume in service.get("volumes", []):
            assert "docker.sock" not in str(volume), name


def test_service_and_worker_wait_for_migrations():
    for name in ("service", "worker"):
        dep = COMPOSE["services"][name]["depends_on"]["migrate"]
        assert dep["condition"] == "service_completed_successfully", name


# --- model_files --------------------------------------------------------------


def test_revision_is_a_full_commit_hash():
    # A branch or tag name could move; a 40-hex commit can't.
    assert re.fullmatch(r"[0-9a-f]{40}", model_files.REVISION)


def test_cached_files_are_used_without_any_hub_call(tmp_path, monkeypatch):
    folder = (
        tmp_path
        / f"models--{model_files.REPO.replace('/', '--')}"
        / "snapshots"
        / model_files.REVISION
    )
    folder.mkdir(parents=True)
    for name in model_files.FILES:
        (folder / name).write_text("x")

    import huggingface_hub

    def no_call(*args, **kwargs):
        raise AssertionError("the Hub was called although the files are there")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", no_call)
    assert model_files.model_path(tmp_path) == folder


def test_missing_file_means_a_download(tmp_path, monkeypatch):
    calls = []
    import huggingface_hub

    def fake(**kwargs):
        calls.append(kwargs)
        return str(tmp_path / "downloaded")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    assert model_files.model_path(tmp_path) == tmp_path / "downloaded"
    assert calls[0]["revision"] == model_files.REVISION
    assert calls[0]["allow_patterns"] == model_files.FILES
