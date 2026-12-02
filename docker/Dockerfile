FROM vemlp-cn-beijing.cr.volces.com/preset-images/pytorch:2.7.1-cu12.8.1-py3.11-ubuntu22.04
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

LABEL maintainer="Neri <neri_intern@manifoldai.cn>"
LABEL description="data pipeline environment image"
LABEL version="1.0.0"

WORKDIR /app

ADD ./pyproject.toml /app

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt update && \
    apt install -y --no-install-recommends \
    libpython3-dev \
    libeigen3-dev

RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    uv sync --index https://pypi.tuna.tsinghua.edu.cn/simple

ENV PATH="/app/.venv/bin:$PATH"