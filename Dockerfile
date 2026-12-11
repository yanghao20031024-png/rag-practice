# RAG 检索服务：Hugging Face Spaces（Docker SDK）版
# 只做检索（/health + /search），不含 agent 依赖。
# torch 用 CPU 版：镜像已经很大了，不要装 CUDA。
# Spaces 要求应用监听 7860 端口（README.md 的 app_port 也是 7860）。
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# sentence-transformers / FlagEmbedding 需要的系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        git \
        curl \
    && rm -rf /var/lib/apt/lists/*

# 先装 CPU 版 torch，避免 requirements 顺带装 CUDA 版 torch
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.0,<3.0"

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 7860

# Spaces 会注入 PORT=7860；本地没设 PORT 时默认 7860
CMD ["sh", "-c", "uvicorn service:app --host 0.0.0.0 --port ${PORT:-7860}"]
