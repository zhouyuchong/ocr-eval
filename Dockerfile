FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_PATH=allenai/olmOCR-2-7B-1025-FP8

RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip git poppler-utils && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml .
COPY src ./src
RUN pip3 install --upgrade pip && pip3 install . 'vllm>=0.8.5'

EXPOSE 8000
CMD ["sh", "-c", "vllm serve \"$MODEL_PATH\" --host 0.0.0.0 --port 8000"]
