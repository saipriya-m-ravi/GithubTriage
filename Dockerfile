# The service image (slice 7 module 10): ONE image, two processes.
#
#   docker build -t githubtriage:local .
#   docker compose --profile app up -d          # service + worker (see compose file)
#
# The same image runs everywhere — laptop, any host. What differs is only the
# environment it starts with (12-factor config): keys, DATABASE_URL, the App's
# private key (mounted as a file). Nothing secret is ever in the image.
#
# Two stages: "build" has uv and compiles; the final stage gets only the
# finished virtualenv and the model files — no uv, no build cache, no source.

# Same pinned base as the sandbox image (python:3.13-slim, by digest: a tag can
# be moved to different contents; a digest can't).
FROM python@sha256:608ead88b4be5e5f73e861b3fc7cc07076c9565a907051140a252e4d7be36534 AS build

# uv 0.9.18 (the version used locally), also by digest.
COPY --from=ghcr.io/astral-sh/uv@sha256:5713fa8217f92b80223bc83aac7db36ec80a84437dbc0d04bbc659cae030d8c9 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# Dependencies first, the project's code second: a code change then reuses the
# cached dependency layer instead of reinstalling everything.
# --frozen: exactly the versions in uv.lock, or fail (never re-resolve).
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
# --no-editable: the project is installed INTO the virtualenv, so the final
# stage needs no source tree.
RUN uv sync --frozen --no-dev --no-editable

# The embedding model, pinned to one revision, downloaded NOW (build time, with
# network) — the running container never downloads anything.
RUN /app/.venv/bin/python -m githubtriage.model_files /opt/models

FROM python@sha256:608ead88b4be5e5f73e861b3fc7cc07076c9565a907051140a252e4d7be36534

# An unprivileged user. If someone finds a hole in the app, they are uid
# 10001 in a container, not root.
RUN useradd --system --no-create-home --uid 10001 --shell /usr/sbin/nologin app \
    && mkdir /data && chown 10001 /data

COPY --from=build /app/.venv /app/.venv
COPY --from=build /opt/models /opt/models

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DATA_DIR=/data \
    MODEL_DIR=/opt/models \
    HF_HUB_OFFLINE=1

USER 10001
WORKDIR /data
EXPOSE 8000

# 0.0.0.0 INSIDE the container is required (the port mapping arrives on the
# container's network interface). Who can reach it is decided by the port
# mapping — compose publishes it on 127.0.0.1 only.
# The worker uses the same image: command `githubtriage-worker`.
CMD ["uvicorn", "githubtriage.service.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
