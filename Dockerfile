FROM python:3.13-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/tmp/huggingface \
    HF_HUB_CACHE=/models/hub \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HOME=/tmp

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgomp1 libsndfile1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /models/hub /models/snapshot/speech_tokenizer /voices \
    && groupadd --gid 10001 tts \
    && useradd --uid 10001 --gid tts --no-create-home --shell /usr/sbin/nologin tts

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv
COPY requirements.txt ./
RUN uv pip install --system --no-cache torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128 \
    && uv pip install --system --no-cache -r requirements.txt \
    && pip check

RUN install -d -o 10001 -g 10001 /logs /models/downloads
ENV QWEN3_TTS_LOG_DIR=/logs \
    QWEN3_TTS_DOWNLOAD_CACHE=/models/downloads
COPY app.py engine.py server.py settings.py voices.py protocol.py management.py measure.py diagnostics.py model_downloads.py ./

USER 10001:10001
EXPOSE 8880
ENTRYPOINT ["python", "/app/app.py"]
CMD ["--serve", "--host", "0.0.0.0", "--voices-dir", "/voices"]
