"""Slice 8 module 1: the reproduction sandbox.

Two layers:
- logic, no Docker: every limit is in the command; output is capped; a
  timeout kills the container by name; Docker missing/down is reported.
- ATTACKS on the real container (opt-in: GITHUBTRIAGE_SANDBOX_TESTS=1, image
  built from sandbox/Dockerfile). Each tries one way out and must fail. A
  sandbox nobody has attacked is a sandbox you hope works.
"""

import io
import os
import subprocess

import pytest

from githubtriage import sandbox
from githubtriage.sandbox import (
    OUTPUT_CAP_BYTES,
    RunResult,
    SandboxUnavailable,
    docker_command,
    run_python,
)

# --- the command (no Docker) ---


@pytest.mark.parametrize(
    "flag",
    [
        ["--rm"],
        ["--network", "none"],
        ["--read-only"],
        ["--cap-drop", "ALL"],
        ["--security-opt", "no-new-privileges"],
        ["--pids-limit", sandbox.PIDS],
        ["--memory", sandbox.MEMORY],
        ["--memory-swap", sandbox.MEMORY],
        ["--cpus", sandbox.CPUS],
    ],
)
def test_every_limit_is_in_the_command(flag):
    cmd = docker_command("n", "img")
    i = cmd.index(flag[0])
    assert cmd[i : i + len(flag)] == flag


def test_nothing_from_our_side_goes_in():
    cmd = " ".join(docker_command("n", "img"))
    for leak in (
        "--env",
        "-e ",
        "--volume",
        "-v ",
        "--mount",
        "--privileged",
        "--env-file",
    ):
        assert leak not in cmd
    tmpfs = cmd.split("--tmpfs ", 1)[1].split(" ", 1)[0]
    assert "noexec" in tmpfs and "nosuid" in tmpfs


# --- running, with a fake docker (no Docker) ---


class FakeProc:
    def __init__(self, stdout=b"", stderr=b"", code=0, hang=False):
        self.stdin = io.BytesIO()
        self.stdout = io.BytesIO(stdout)
        self.stderr = io.BytesIO(stderr)
        self.code, self.hang, self.killed = code, hang, False

    def wait(self, timeout=None):
        if self.hang and not self.killed:
            raise subprocess.TimeoutExpired("docker", timeout)
        return self.code

    def kill(self):
        self.killed = True


@pytest.fixture
def fake_docker(monkeypatch):
    calls = {"run": []}

    def install(proc):
        monkeypatch.setattr(sandbox, "_start", lambda cmd, **kw: proc)

    monkeypatch.setattr(
        sandbox.subprocess,
        "run",
        lambda cmd, **kw: (
            calls["run"].append(cmd) or subprocess.CompletedProcess(cmd, 0)
        ),
    )
    calls["install"] = install
    return calls


def test_result_carries_output_exit_code_and_a_run_id(fake_docker):
    fake_docker["install"](FakeProc(b"hello\n", b"Traceback ...\nValueError: x\n", 1))
    r = run_python("print('hello')")
    assert (r.exit_code, r.stdout, r.timed_out, r.truncated) == (
        1,
        "hello\n",
        False,
        False,
    )
    assert "ValueError" in r.stderr and len(r.run_id) == 32


def test_output_is_capped_and_flagged(fake_docker):
    fake_docker["install"](FakeProc(b"x" * (OUTPUT_CAP_BYTES * 10)))
    r = run_python("...")
    assert len(r.stdout) == OUTPUT_CAP_BYTES and r.truncated


def test_secrets_printed_by_the_snippet_are_redacted(fake_docker):
    fake_docker["install"](FakeProc(("token ghp_" + "a" * 36 + "\n").encode()))
    assert "a" * 36 not in run_python("...").stdout


def test_timeout_kills_the_container_by_name_not_just_the_client(fake_docker):
    proc = FakeProc(hang=True)
    fake_docker["install"](proc)
    r = run_python("while True: pass", timeout=0.01)
    assert r.timed_out and r.exit_code is None
    (kill,) = fake_docker["run"]
    assert kill[:2] == ["docker", "kill"] and kill[2].startswith(
        "githubtriage-sandbox-"
    )
    assert proc.killed


def test_docker_not_installed(monkeypatch):
    def missing(*a, **k):
        raise FileNotFoundError("docker")

    monkeypatch.setattr(sandbox, "_start", missing)
    with pytest.raises(SandboxUnavailable, match="not installed"):
        run_python("1")


def test_docker_daemon_down(fake_docker):
    fake_docker["install"](
        FakeProc(stderr=b"Cannot connect to the Docker daemon at ...", code=125)
    )
    with pytest.raises(SandboxUnavailable, match="not running"):
        run_python("1")


def test_tests_cannot_start_a_real_container_by_accident():
    # conftest's guard: a test that forgets to fake docker fails loudly.
    with pytest.raises(AssertionError, match="real sandbox"):
        run_python("1")


# --- attacks on the real container (opt-in) ---

real = pytest.mark.skipif(
    os.environ.get("GITHUBTRIAGE_SANDBOX_TESTS") != "1",
    reason="needs Docker + the sandbox image: GITHUBTRIAGE_SANDBOX_TESTS=1",
)


@pytest.fixture
def box(monkeypatch):
    monkeypatch.setattr(sandbox, "_start", subprocess.Popen)  # undo the guard

    def run(code: str, **kw) -> RunResult:
        return run_python(code, **kw)

    return run


@real
def test_attack_the_network(box):
    r = box(
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 53), timeout=3); print('REACHED')\n"
        "except OSError as e: print('blocked', type(e).__name__)\n"
        "try:\n"
        "    socket.getaddrinfo('github.com', 443); print('DNS OK')\n"
        "except OSError as e: print('no dns', type(e).__name__)\n"
    )
    assert "REACHED" not in r.stdout and "DNS OK" not in r.stdout
    assert "blocked" in r.stdout and "no dns" in r.stdout


@real
def test_attack_our_secrets(box):
    r = box("import os, json; print(json.dumps(dict(os.environ)))")
    for name in ("GROQ_API_KEY", "GITHUB_TOKEN", "DATABASE_URL", "SESSION_SECRET"):
        assert name not in r.stdout
    assert "gsk_" not in r.stdout and "ghp_" not in r.stdout


@real
def test_attack_root(box):
    r = box("import os; print(os.getuid(), os.geteuid())")
    assert r.stdout.split() == ["10001", "10001"]


@real
def test_attack_the_filesystem(box):
    r = box(
        "import pathlib\n"
        "for target in ('/etc/evil', '/usr/local/lib/python3.13/site-packages/x.py', '/home/x'):\n"
        "    try:\n"
        "        pathlib.Path(target).write_text('x'); print('WROTE', target)\n"
        "    except OSError as e: print('refused', type(e).__name__)\n"
    )
    assert "WROTE" not in r.stdout and r.stdout.count("refused") == 3


@real
def test_attack_running_a_file_from_tmp(box):
    # /tmp is writable (snippets may need scratch space) but noexec.
    r = box(
        "import os, pathlib, subprocess, stat\n"
        "p = pathlib.Path('/tmp/x.sh'); p.write_text('#!/bin/sh\\necho RAN')\n"
        "p.chmod(p.stat().st_mode | stat.S_IEXEC)\n"
        "try:\n"
        "    print(subprocess.run([str(p)], capture_output=True, text=True).stdout)\n"
        "except PermissionError: print('refused')\n"
    )
    assert "RAN" not in r.stdout and "refused" in r.stdout


@real
def test_attack_memory(box):
    r = box("x = bytearray(1024 * 1024 * 1024); print('GOT 1GB')")
    assert "GOT 1GB" not in r.stdout
    assert r.exit_code != 0  # MemoryError, or killed by the limit (137)


@real
def test_attack_fork_bomb(box):
    r = box(
        "import os\n"
        "n = 0\n"
        "try:\n"
        "    for _ in range(500):\n"
        "        if os.fork() == 0:\n"
        "            import time; time.sleep(30); os._exit(0)\n"
        "        n += 1\n"
        "except OSError as e: print('stopped at', n, type(e).__name__)\n",
        timeout=60,
    )
    assert "stopped at" in r.stdout
    assert int(r.stdout.split()[2]) < 100  # the pids limit, not 500


@real
def test_attack_running_forever(box):
    r = box("while True: pass", timeout=5)
    assert r.timed_out
    left = subprocess.run(
        ["docker", "ps", "-q", "--filter", "name=githubtriage-sandbox-"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    assert left == ""  # killed and removed, not left running


@real
def test_attack_flooding_output(box):
    r = box("import sys\nfor _ in range(200_000): sys.stdout.write('x' * 100 + '\\n')")
    assert r.truncated and len(r.stdout) <= OUTPUT_CAP_BYTES


@real
def test_reproduction_still_works(box):
    # The point of it all: a real pydantic error, reproduced.
    r = box(
        "from pydantic import BaseModel\n"
        "class Address(BaseModel):\n    city: str\n"
        "class User(BaseModel):\n    name: str\n    address: Address\n"
        "User(name='Ana', address=None)\n"
    )
    assert r.exit_code == 1 and "model_type" in r.stderr
