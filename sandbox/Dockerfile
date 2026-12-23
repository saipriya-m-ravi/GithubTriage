# The reproduction sandbox image (slice 8 module 1).
#
#   docker build -t githubtriage-sandbox:pydantic-2.14.4 sandbox/
#
# Everything a snippet may use is decided HERE, at build time, with network:
# a pinned Python base (by digest, not a tag that can move) and one pinned
# pydantic. At run time the container has no network, so nothing can be
# installed — which also rules out typosquatted packages (no pip_install tool).
# The pydantic version matches the docs the bot answers from (v2.14.4).

FROM python@sha256:608ead88b4be5e5f73e861b3fc7cc07076c9565a907051140a252e4d7be36534

RUN pip install --no-cache-dir "pydantic==2.14.4" \
    && pip uninstall -y pip setuptools wheel 2>/dev/null || true

# An unprivileged user with no home directory of its own and no shell login.
RUN useradd --system --no-create-home --uid 10001 --shell /usr/sbin/nologin sandbox

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0

USER 10001
WORKDIR /tmp
# The snippet arrives on stdin: no files mounted from the host, ever.
ENTRYPOINT ["python", "-I", "-"]
