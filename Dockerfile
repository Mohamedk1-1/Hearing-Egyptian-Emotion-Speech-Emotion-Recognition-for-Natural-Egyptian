# Hearing Egyptian Emotion: the submitted image.
# Default command: evaluate the saved model on the test data (CPU, no training), print the
# metrics, training curves and error analysis, and write plots to /app/outputs.
# The same image serves the demo: a Flutter web app on top of the FastAPI backend.
#
# Build the submission (models/emotion_bundle/ and test_data/ must exist, see README):
#   docker build -t <dockerhub-user>/dsai456-2627-<team>:final .
# Build the demo only, without test data (what docker compose does):
#   docker build --build-arg REQUIRE_TEST_DATA=0 -t egyptian-emotion .

# 1. Build the Flutter web app (frontend/) with a pinned Flutter SDK.
FROM debian:bookworm-slim AS web
RUN apt-get update && apt-get install -y --no-install-recommends git curl unzip xz-utils ca-certificates \
    && rm -rf /var/lib/apt/lists/*
ARG FLUTTER_VERSION=3.50.3
RUN git clone --depth 1 --branch ${FLUTTER_VERSION} https://github.com/flutter/flutter.git /flutter
ENV PATH=/flutter/bin:$PATH FLUTTER_SUPPRESS_ANALYTICS=true
RUN git config --global --add safe.directory /flutter && flutter config --no-analytics --enable-web \
    && flutter precache --web --no-android --no-ios --no-linux --no-windows --no-macos --no-fuchsia
WORKDIR /src
COPY frontend/pubspec.yaml frontend/pubspec.lock ./
RUN flutter pub get
COPY frontend/ ./
RUN flutter build web --release --no-web-resources-cdn

# 2. The evaluation, API and demo.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONHASHSEED=0 \
    MPLBACKEND=Agg \
    NUMBA_CACHE_DIR=/tmp/numba \
    EMOTION_BUNDLE=/app/models/emotion_bundle \
    TEST_DATA=/app/test_data \
    OUTPUT_DIR=/app/outputs \
    HF_HOME=/app/.cache/huggingface \
    HF_HUB_DISABLE_XET=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860

# ffmpeg lets the demo read m4a / mp4 uploads. The evaluation itself only reads WAV.
ARG INSTALL_FFMPEG=1
RUN if [ "$INSTALL_FFMPEG" = "1" ]; then \
        apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 && rm -rf /var/lib/apt/lists/*; \
    fi

WORKDIR /app

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install torch==2.15.0 --index-url ${TORCH_INDEX} \
    && pip install -r requirements.txt

COPY backend backend
COPY demo demo
COPY evaluation evaluation
COPY scripts scripts
COPY tests tests
COPY README.md TODO.md ./
COPY --from=web /src/build/web frontend/build/web
COPY models/emotion_bundle models/emotion_bundle

# A file under 1 MB is a Git LFS pointer, not the weights.
RUN test -f models/emotion_bundle/model.pt && [ "$(stat -c %s models/emotion_bundle/model.pt)" -gt 1000000 ] \
    || { echo "models/emotion_bundle/model.pt is missing or is only a Git LFS pointer: run git lfs pull (or unzip emotion_bundle.zip there) before building"; exit 1; }

# test_data/ is not in the repository. The submission needs it (the default); the demo does not.
ARG REQUIRE_TEST_DATA=1
RUN --mount=type=bind,source=.,target=/context \
    if [ -f /context/test_data/test.csv ]; then cp -r /context/test_data /app/test_data; \
    elif [ "$REQUIRE_TEST_DATA" = "1" ]; then echo "test_data/test.csv is missing: run scripts/build_test_data.py before building"; exit 1; \
    fi

EXPOSE 8000 7860

# Other commands, same image:
#   demo:  docker run --rm -p 8000:8000 <image> uvicorn backend.api:app --host 0.0.0.0 --port 8000
#          then open http://localhost:8000 (Flutter web app; the API is at /docs)
#   old Gradio demo: docker run --rm -p 7860:7860 <image> python demo/app.py
#   tests: docker run --rm <image> pytest -q
CMD ["python", "-m", "evaluation"]
