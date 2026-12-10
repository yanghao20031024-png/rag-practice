"""把 RAG 检索暴露成 HTTP 服务。

为什么要拆服务：
agent 的依赖（langgraph / fastapi）和 RAG 的依赖（torch / sentence-transformers）
几乎不相交。装进一个环境，要么背 2GB 的 torch，要么污染另一边的版本。
服务边界就是依赖边界——共享能力时，共享接口，不共享环境。

启动（本地，Windows / macOS / Linux 通用）：
    python -m uvicorn service:app --host 0.0.0.0 --port 8001

部署见 DEPLOY.md；部署时端口由环境变量 PORT 决定，不用改代码。
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from rag.chunking import split_by_heading
from rag.pipeline import build_index, retrieve

# 相对项目根目录定位，不依赖当前工作目录。
# 无论从哪里启动（本地终端、Docker、Railway），都能找到 corpus/manual.md。
MANUAL_PATH = Path(__file__).resolve().parent / "corpus" / "manual.md"

_index: list[dict] | None = None


def get_index() -> list[dict]:
    """建索引（只建一次）。"""
    global _index

    if _index is None:
        text = MANUAL_PATH.read_text(encoding="utf-8")
        _index = build_index(
            [{"doc_id": "MANUAL", "text": text}],
            splitter=split_by_heading,
        )

    return _index


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """启动时把整条链路都跑一遍。

    只建索引是不够的：retrieve() 内部还会用 Reranker，而 Reranker 是
    第一次调用时才加载的。如果只预热 Embedding，第一个真实请求仍要等
    十几秒加载 Reranker，就会撞上调用方的工具超时。

    教训：预热要覆盖整条链路，不能只预热第一步。
    """
    index = get_index()

    # 跑一次完整检索，把 Reranker 也加载起来
    retrieve("预热请求", index, candidate_count=1)

    yield


app = FastAPI(title="RAG 检索服务", version="1.0.0", lifespan=lifespan)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=2, ge=1, le=5)


@app.get("/health")
def health() -> dict:
    """健康检查：agent 启动时用它确认依赖服务在线。"""
    try:
        return {"status": "ok", "chunks": len(get_index())}
    except Exception as exc:
        return {"status": "error", "detail": f"{type(exc).__name__}: {exc}"}


@app.post("/search")
def search(request: SearchRequest) -> dict:
    """检索入口，返回带分数的候选条目。"""
    results = retrieve(request.query, get_index(), candidate_count=request.top_k)

    return {
        "results": [
            {
                "doc_id": item["doc_id"],
                "title": item["text"].splitlines()[0].strip(),
                "text": item["text"],
                "score": item["score"],
            }
            for item in results
        ]
    }
