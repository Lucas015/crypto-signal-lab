# The API image.
#
# Build context is the REPOSITORY ROOT, not api/ — the service depends on the
# sibling `core` package, which is not published to PyPI and so has to be copied in.
# See docker-compose.yml, which sets `context: .` and `dockerfile: api/Dockerfile`.
#
# INSTALL_DEV=true (the default, and what compose uses) adds pytest and ruff and
# copies the test suites in, so `make test` and `make lint` can run in the container.
# Pass INSTALL_DEV=false for a lean deployment image.
FROM python:3.12-slim

ARG INSTALL_DEV=true

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# curl is only here for the container healthcheck; nothing in the app uses it.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Dependency metadata first, so a source-only change does not reinstall
# numpy/pandas/scikit-learn — the slowest layer by a wide margin.
COPY core/pyproject.toml core/README.md ./core/
COPY api/pyproject.toml api/README.md ./api/

# Hatchling reads the package directory at install time, so it has to exist.
RUN mkdir -p core/src/csl api/src/cslapi \
    && touch core/src/csl/__init__.py api/src/cslapi/__init__.py \
    && if [ "$INSTALL_DEV" = "true" ]; then \
         pip install -e "./core[data,dev]" && pip install -e "./api[dev]"; \
       else \
         pip install -e "./core[data]" && pip install -e "./api"; \
       fi

# Editable installs plus the real sources. Editable rather than copied-in because
# docker-compose mounts these paths for live editing; a non-editable install would
# shadow the mount and quietly run the baked-in copy instead.
COPY core/src ./core/src
COPY api/src ./api/src
COPY core/scripts ./core/scripts

# Tests travel with the image so it can check itself without a bind mount.
# Compose mounts the same paths, so edits are picked up without a rebuild.
# `notebooks/` is deliberately NOT copied — it is only needed by `make lint` and
# `make notebook`, both of which get it from the compose mount, and the executed
# notebook carries ~400KB of embedded figures.
COPY core/tests ./core/tests
COPY api/tests ./api/tests

# Where fetched candles are cached. Mounted as a named volume in compose so a
# restart does not refetch five years of history from the exchange.
RUN mkdir -p /app/core/data/cache
ENV CSL_CACHE_DIR=/app/core/data/cache

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=40s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["csl-api", "--host", "0.0.0.0", "--port", "8000"]
