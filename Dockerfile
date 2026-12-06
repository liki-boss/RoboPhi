# Robo Phi pipeline on Linux (CPU only). Models are fetched and checked at build time, so the image runs offline.
#
#   docker build -t robophi .
#   docker run --rm -v "$PWD/samples_stereo/demo:/data/demo:ro" -v "$PWD/out:/app/output_stereo" robophi \
#       egoannot stereo run /data/demo --provider mock
FROM python:3.12.10-slim-bookworm

# ffmpeg: H.264 proxies and the demo cut; libgl1/libglib2.0-0: OpenCV (pulled in by MediaPipe);
# libegl1/libgles2: MediaPipe's task library loads them even on CPU; libportaudio2: MediaPipe import
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 libegl1 libgles2 libportaudio2 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

COPY docker/constraints.txt docker/constraints.txt
COPY pyproject.toml README.md LICENSE ./
COPY egoannot egoannot
RUN pip install -c docker/constraints.txt ".[hands,stereo,viz,export,studio,gemini,anthropic,dev]"

COPY scripts scripts
RUN python scripts/fetch_models.py --stereo

COPY configs configs
COPY tests tests

CMD ["egoannot", "--help"]
