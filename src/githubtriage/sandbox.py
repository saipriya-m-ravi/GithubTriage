"""Run untrusted Python in a throwaway, locked-down container (slice 8 module 1).

    result = run_python("from pydantic import BaseModel\n...")

The snippet comes from an issue — written by anyone on the internet — and the
LLM may change it. So it runs as if it were hostile. Each limit below closes a
specific door; the container is destroyed after every run.

    door                                  closed by
    ----------------------------------    ------------------------------------------
    reach the internet / our network      --network none
    read our secrets                      nothing passed in: no env vars from us, no
                                          mounts; the code arrives on stdin
    change the system / plant files       --read-only root filesystem; a small /tmp
                                          (noexec: nothing written there can run)
    become root / gain privileges         non-root user (image), --cap-drop ALL,
                                          --security-opt no-new-privileges
    eat the machine                       --memory (no swap), --cpus, --pids-limit
                                          (fork bombs), a wall-clock timeout
    run forever                           timeout → the container is KILLED by name
                                          (killing the docker CLI alone would leave
                                          the container running)
    flood us with output                  stdout/stderr read with a cap; the rest is
                                          drained and dropped, so memory stays bounded
    leave traces behind                   --rm: removed after every run

What it returns is still untrusted: capped, secret-redacted text for the agent
(and later the maintainer) to read — never to execute or follow.
"""

import logging
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass

from githubtriage.config import settings
from githubtriage.logging_setup import redact

logger = logging.getLogger(__name__)

OUTPUT_CAP_BYTES = 5_000  # per stream, what the agent sees (DESIGN R4)
TIMEOUT_SECONDS = 30
MEMORY = "256m"
CPUS = "1"
PIDS = "64"
TMP_SIZE = "16m"
# The only environment inside: set in the image, nothing from our process.


# Our own name for starting the container, so tests can replace exactly this
# (patching subprocess.Popen itself would break every subprocess call).
_start = subprocess.Popen


class SandboxUnavailable(RuntimeError):
    """Docker isn't installed or the daemon isn't running."""


@dataclass(frozen=True)
class RunResult:
    run_id: str  # logged by us; module 5 checks a verdict's evidence against it
    exit_code: int | None  # None when killed by the timeout
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool
    truncated: bool  # some output was dropped (over the cap)


def docker_command(name: str, image: str) -> list[str]:
    """The full `docker run` line. Built in one place so a test can check every
    limit is there — a missing flag is a hole you can't see from the outside."""
    return [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--interactive",  # stdin: how the code gets in (no mounts)
        "--network",
        "none",
        "--read-only",
        "--tmpfs",
        f"/tmp:rw,noexec,nosuid,nodev,size={TMP_SIZE}",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--pids-limit",
        PIDS,
        "--memory",
        MEMORY,
        "--memory-swap",
        MEMORY,  # = memory: no swap to spill into
        "--cpus",
        CPUS,
        "--ulimit",
        "nofile=256:256",
        image,
    ]


def _drain(stream, cap: int, sink: list, flags: dict) -> None:
    """Keep the first `cap` bytes; read and drop the rest so the process never
    blocks on a full pipe and our memory stays bounded."""
    kept = 0
    while chunk := stream.read(4096):
        if kept < cap:
            take = chunk[: cap - kept]
            sink.append(take)
            kept += len(take)
            if len(take) < len(chunk):
                flags["truncated"] = True
        else:
            flags["truncated"] = True
    stream.close()


def _clean(raw: bytes) -> str:
    return redact(raw.decode("utf-8", errors="replace"))


def run_python(
    code: str, *, image: str | None = None, timeout: float = TIMEOUT_SECONDS
) -> RunResult:
    image = image or settings.sandbox_image
    run_id = uuid.uuid4().hex
    name = f"githubtriage-sandbox-{run_id[:12]}"
    started = time.monotonic()
    try:
        proc = _start(
            docker_command(name, image),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError as e:
        raise SandboxUnavailable("docker is not installed") from e

    out, err, flags = [], [], {"truncated": False}
    readers = [
        threading.Thread(
            target=_drain, args=(proc.stdout, OUTPUT_CAP_BYTES, out, flags)
        ),
        threading.Thread(
            target=_drain, args=(proc.stderr, OUTPUT_CAP_BYTES, err, flags)
        ),
    ]
    for reader in readers:
        reader.start()
    try:
        proc.stdin.write(code.encode("utf-8"))
        proc.stdin.close()
    except (BrokenPipeError, OSError):
        pass  # the container already exited (e.g. image missing): see stderr

    timed_out = False
    try:
        exit_code = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        exit_code = None
        # The docker CLI is only a client: killing it would leave the
        # container running. Kill the container itself, by its name.
        subprocess.run(
            ["docker", "kill", name], capture_output=True, timeout=30, check=False
        )
        proc.kill()
        proc.wait(timeout=30)
    for reader in readers:
        reader.join(timeout=10)

    stderr = _clean(b"".join(err))
    if exit_code == 125 and ("daemon" in stderr or "Cannot connect" in stderr):
        raise SandboxUnavailable("the Docker daemon is not running")
    result = RunResult(
        run_id=run_id,
        exit_code=exit_code,
        stdout=_clean(b"".join(out)),
        stderr=stderr,
        duration_seconds=round(time.monotonic() - started, 2),
        timed_out=timed_out,
        truncated=flags["truncated"],
    )
    logger.info(
        "sandbox run %s: exit %s in %.1fs%s",
        run_id,
        exit_code,
        result.duration_seconds,
        " (timed out)" if timed_out else "",
    )
    return result
