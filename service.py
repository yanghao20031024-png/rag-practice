"""把 RAG 检索暴露成 HTTP 服务。

为什么要拆服务：
agent 的依赖（langgraph / fastapi）和 RAG 的依赖（torch / sentence-transformers）
几乎不相交。装进一个环境，要么背 2GB 的 torch，要么污染另一边的版本。
服务边界就是依赖边界——共享能力时，共享接口，不共享环境。

启动：
    cd F:\rag-practice
    .venv\\Scripts\\python.exe -m uvicorn service:app --port 8001

文档上传：
    POST /documents 需要请求头 X-API-Key 与环境变量 RAG_API_KEY 一致。
    未配置 RAG_API_KEY 时接口直接禁用（fail closed），避免任何人都能往
    知识库里塞假资料，造成知识库投毒。
"""

import hashlib
import hmac
import os
import re
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field

from rag.chunking import split_by_heading
from rag.pipeline import build_index, retrieve

MANUAL_PATH = Path("corpus/manual.md")
UPLOAD_DIR = Path("corpus/uploads")

# 上传是写知识库的操作，必须比只读检索更保守：只收纯文本类文档，
# 并限制单文件大小，避免大文件拖垮内存索引和 embedding 计算。
MAX_UPLOAD_BYTES = 2 * 1024 * 1024
ALLOWED_UPLOAD_SUFFIXES = {".md", ".txt"}

_index: list[dict] | None = None
_index_lock = threading.RLock()


def _safe_stem(stem: str) -> str:
    """把文件名主体清洗成可安全落盘、也可拼进 doc_id 的形式。"""
    safe = "".join(
        char if char.isalnum() or char in "-_"
        else "-"
        for char in stem
    )
    safe = re.sub(r"-+", "-", safe).strip("-_")
    return (safe[:80].strip("-_") or "document")


def _upload_doc_id(path: Path) -> str:
    """上传文档的 doc_id 前缀。

    加 UPLOAD- 前缀并带扩展名，避免与 MANUAL#n 冲突，也避免同名
    .md/.txt 在启动重载时互相覆盖。build_index 切出多块后会继续
    追加 #0、#1 等后缀。
    """
    suffix = path.suffix.lower().lstrip(".") or "txt"
    return f"UPLOAD-{_safe_stem(path.stem)}-{suffix}"


def _load_raw_documents() -> list[dict]:
    """读取启动时要建索引的全部文档：内置手册 + 已上传文档。"""
    documents = [
        {
            "doc_id": "MANUAL",
            "text": MANUAL_PATH.read_text(encoding="utf-8"),
        }
    ]

    if not UPLOAD_DIR.is_dir():
        return documents

    seen_doc_ids = {"MANUAL"}
    for path in sorted(UPLOAD_DIR.iterdir(), key=lambda item: item.name):
        if not path.is_file() or path.suffix.lower() not in ALLOWED_UPLOAD_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            # 单个损坏的上传文件不应拖垮整个检索服务；跳过并留下日志。
            print(f"跳过无法读取的上传文档 {path}: {type(exc).__name__}: {exc}")
            continue
        if text.strip():
            doc_id = _upload_doc_id(path)
            # 不同原文件名清洗后可能同名（如 a!.md / a?.md），启动重载时去重，
            # 避免 retrieve 按 doc_id 建表时后一块覆盖前一块。
            unique_doc_id = doc_id
            counter = 2
            while unique_doc_id in seen_doc_ids:
                unique_doc_id = f"{doc_id}-{counter}"
                counter += 1
            seen_doc_ids.add(unique_doc_id)
            documents.append({"doc_id": unique_doc_id, "text": text})

    return documents


def get_index() -> list[dict]:
    """建索引（只建一次），包含 corpus/uploads/ 下已有文档。"""
    global _index

    with _index_lock:
        if _index is None:
            _index = build_index(
                _load_raw_documents(),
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
    # 上传会增量修改同一份内存索引；检索期间持锁，避免读到一半更新的状态。
    with _index_lock:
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


def _require_upload_api_key(x_api_key: str | None) -> None:
    """校验上传鉴权；未配置密钥时 fail closed，绝不放行匿名上传。"""
    configured_key = os.environ.get("RAG_API_KEY", "").strip()
    if not configured_key:
        raise HTTPException(
            status_code=503,
            detail="服务器未配置 RAG_API_KEY，文档上传接口已禁用；请先配置 RAG_API_KEY",
        )
    if not x_api_key or not hmac.compare_digest(x_api_key, configured_key):
        raise HTTPException(status_code=401, detail="X-API-Key 缺失或不正确")


def _safe_upload_path(original_filename: str | None, content: bytes) -> Path:
    """生成 corpus/uploads/ 下的安全保存路径。

    只取文件名的最后一段，丢弃任何目录成分，防 ../ 路径穿越；
    再加 UTC 时间戳和内容哈希，避免重名覆盖已有文档或 manual.md。
    """
    raw_name = (original_filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    suffix = Path(raw_name).suffix.lower()
    # 原始主体最多保留 48 字，给时间戳和哈希留位置，避免 doc_id 截断后重名。
    stem = _safe_stem(Path(raw_name).stem)[:48].strip("-_") or "document"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")
    digest = hashlib.sha256(content).hexdigest()[:8]
    filename = f"{stem}-{timestamp}-{digest}{suffix}"

    upload_dir = UPLOAD_DIR.resolve()
    candidate = (upload_dir / filename).resolve()
    if candidate.parent != upload_dir:
        raise HTTPException(status_code=400, detail="文件名不合法")

    counter = 2
    while candidate.exists():
        candidate = upload_dir / f"{stem}-{timestamp}-{digest}-{counter}{suffix}"
        counter += 1
    return candidate


@app.post("/documents")
async def upload_document(
    file: UploadFile = File(...),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """上传 .md/.txt 文档，保存原文并增量加入内存索引。

    鉴权必须先于读文件：未授权请求不应触发文件处理。上传成功后无需
    重启，/search 立即可检索到新内容；服务本地重启时也会重新加载
    corpus/uploads/ 下的文档。
    """
    _require_upload_api_key(x_api_key)

    raw_name = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    suffix = Path(raw_name).suffix.lower()
    if suffix not in ALLOWED_UPLOAD_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail="只支持上传 .md 或 .txt 文件",
        )

    # 只多读 1 字节来判断是否超限，避免把任意大的文件整份读进内存。
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"文件过大，单文件上限为 {MAX_UPLOAD_BYTES // (1024 * 1024)}MB",
        )
    if not content.strip():
        raise HTTPException(status_code=400, detail="文件内容不能为空")

    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=400,
            detail="文件必须是 UTF-8 编码的文本",
        ) from None
    if not text.strip():
        raise HTTPException(status_code=400, detail="文件内容不能为空")

    with _index_lock:
        index = get_index()
        saved_path = _safe_upload_path(file.filename, content)
        entries = build_index(
            [{"doc_id": _upload_doc_id(saved_path), "text": text}],
            splitter=split_by_heading,
        )
        if not entries:
            raise HTTPException(
                status_code=400,
                detail="文档内容过短或无法切分，未加入知识库",
            )

        existing_ids = {item["doc_id"] for item in index}
        if any(item["doc_id"] in existing_ids for item in entries):
            raise HTTPException(
                status_code=409,
                detail="文档 ID 已存在，请稍后重试上传",
            )

        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        # 先落盘再入索引：进程若在两者之间退出，重启加载仍能恢复这份资料。
        with saved_path.open("xb") as saved_file:
            saved_file.write(content)
        index.extend(entries)

    return {
        "filename": saved_path.name,
        "chunk_count": len(entries),
        "doc_ids": [item["doc_id"] for item in entries],
    }
