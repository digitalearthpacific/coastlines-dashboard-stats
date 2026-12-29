# Build tippecanoe (makes the PMTiles file)
FROM debian:bookworm-slim AS tippecanoe
RUN apt-get update && apt-get install -y build-essential git libsqlite3-dev zlib1g-dev
RUN git clone --depth 1 --branch 2.79.0 https://github.com/felt/tippecanoe /tippecanoe \
    && make -C /tippecanoe -j \
    && make -C /tippecanoe install

FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS app
# rasterio needs libexpat, which the slim image doesn't have
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=tippecanoe /usr/local/bin/tippecanoe /usr/local/bin/tippecanoe

WORKDIR /code
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
ENV PATH="/code/.venv/bin:$PATH" PYTHONPATH=/code PYTHONUNBUFFERED=1

COPY src src
# Source data is downloaded here when the scripts start
RUN mkdir data

# Test image: adds pytest and the tests. CI runs it before pushing the image.
FROM app AS test
# A test reads the tiles back with this
COPY --from=tippecanoe /usr/local/bin/tippecanoe-decode /usr/local/bin/tippecanoe-decode
RUN uv sync --frozen --no-install-project
COPY tests tests
CMD ["pytest"]

# The image Argo runs. It is the last stage, so a plain `docker build` makes it.
FROM app
