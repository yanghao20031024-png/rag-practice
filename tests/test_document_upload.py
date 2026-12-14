"""POST /documents 文档上传接口测试。

真实验证：鉴权、文件校验、安全落盘、标题切分、内存索引增量更新、
启动时加载已有上传文档、上传后经 /search 检索。

Stub：Embedding 与 Reranker 模型。用确定性的字符 n-gram 向量和
关键词重合分数替代，避免测试加载 BGE / FlagEmbedding 重模型。
"""

import hashlib
import math

import pytest
from fastapi.testclient import TestClient

import service
from rag import pipeline

API_KEY = "test-secret"
AUTH_HEADERS = {"X-API-Key": API_KEY}

MANUAL_TEXT = """# 故障手册

## 购物车为空

故障现象：用户使用积分购买商品时，系统提示购物车为空，无法完成结算。
处理方案：检查商品是否成功加入购物车，并确认商品当前处于有效状态。

## 积分不足

故障现象：用户提交积分兑换订单时，系统提示积分不足。
处理方案：查询用户当前可用积分，并核对商品兑换所需积分。
"""

UPLOAD_TEXT = """# 新增故障

## 紫色河马校验码失效

故障现象：用户输入紫色河马校验码后，系统提示校验码已经失效。
处理方案：检查校验码有效期和缓存状态，必要时重新生成校验码。

## 蓝牙耳机配对失败

故障现象：蓝牙耳机进入配对模式后，手机始终搜索不到设备。
处理方案：清除旧配对记录，重启耳机后重新进入配对模式。
"""


def _fake_encode_one(text: str) -> list[float]:
    """确定性字符二元组向量，只用于测试检索链路。"""
    vector = [0.0] * 128
    compact = "".join(text.split())
    grams = [compact[i : i + 2] for i in range(max(0, len(compact) - 1))]
    for gram in grams or [compact]:
        digest = hashlib.sha256(gram.encode("utf-8")).digest()
        vector[digest[0] % len(vector)] += 1.0
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def _fake_rerank(query: str, docs: list[dict], top_k: int | None = None):
    """按查询字符二元组与文档的重合度打分，替代真实 Reranker。"""
    compact_query = "".join(query.split())
    grams = {
        compact_query[i : i + 2]
        for i in range(max(0, len(compact_query) - 1))
    }
    ranked = []
    for doc in docs:
        compact_text = "".join(doc["text"].split())
        score = sum(1.0 for gram in grams if gram in compact_text)
        ranked.append((doc["doc_id"], score))
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked[:top_k] if top_k else ranked


@pytest.fixture()
def client(tmp_path, monkeypatch):
    manual_path = tmp_path / "manual.md"
    manual_path.write_text(MANUAL_TEXT, encoding="utf-8")
    upload_dir = tmp_path / "uploads"

    monkeypatch.setattr(service, "MANUAL_PATH", manual_path)
    monkeypatch.setattr(service, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(service, "_index", None)
    monkeypatch.setenv("RAG_API_KEY", API_KEY)
    monkeypatch.setattr(pipeline, "encode_one", _fake_encode_one)
    monkeypatch.setattr(pipeline, "rerank", _fake_rerank)

    # 不用 with TestClient，避免触发 lifespan 预热；接口本身会按需建索引。
    test_client = TestClient(service.app, raise_server_exceptions=False)
    yield test_client, upload_dir, manual_path
    service._index = None


def _upload(client, filename="new-fault.md", content=UPLOAD_TEXT, headers=AUTH_HEADERS):
    if isinstance(content, str):
        content = content.encode("utf-8")
    return client.post(
        "/documents",
        headers=headers,
        files={"file": (filename, content, "text/markdown")},
    )


def test_upload_requires_correct_api_key(client):
    test_client, upload_dir, _ = client

    missing = _upload(test_client, headers={})
    wrong = _upload(test_client, headers={"X-API-Key": "wrong"})

    assert missing.status_code == 401
    assert wrong.status_code == 401
    assert not upload_dir.exists()


def test_upload_fails_closed_when_api_key_not_configured(client, monkeypatch):
    test_client, upload_dir, _ = client
    monkeypatch.delenv("RAG_API_KEY", raising=False)

    response = _upload(test_client)

    assert response.status_code == 503
    assert "RAG_API_KEY" in response.json()["detail"]
    assert not upload_dir.exists()


def test_upload_rejects_unsupported_type_and_oversized_file(client):
    test_client, upload_dir, _ = client

    unsupported = _upload(test_client, filename="fault.pdf")
    oversized = _upload(
        test_client,
        filename="large.md",
        content=b"a" * (service.MAX_UPLOAD_BYTES + 1),
    )

    assert unsupported.status_code == 400
    assert oversized.status_code == 413
    assert not upload_dir.exists()


def test_upload_rejects_empty_invalid_utf8_and_too_short_content(client):
    test_client, upload_dir, _ = client

    empty = _upload(test_client, content=b"   \n")
    invalid = _upload(test_client, content=b"\xff\xfe\x00\x01")
    too_short = _upload(test_client, content="太短")

    assert empty.status_code == 400
    assert invalid.status_code == 400
    assert too_short.status_code == 400
    assert not upload_dir.exists()


def test_upload_saves_chunks_indexes_and_search_finds_new_content(client):
    test_client, upload_dir, _ = client
    before = test_client.get("/health").json()["chunks"]

    response = _upload(test_client)

    assert response.status_code == 200
    payload = response.json()
    assert payload["chunk_count"] == 2
    assert len(payload["doc_ids"]) == 2
    assert all(doc_id.startswith("UPLOAD-") for doc_id in payload["doc_ids"])
    saved_path = upload_dir / payload["filename"]
    assert saved_path.read_text(encoding="utf-8") == UPLOAD_TEXT
    assert test_client.get("/health").json()["chunks"] == before + 2

    search = test_client.post(
        "/search",
        json={"query": "紫色河马校验码失效怎么办", "top_k": 2},
    )
    assert search.status_code == 200
    result_ids = [item["doc_id"] for item in search.json()["results"]]
    assert payload["doc_ids"][0] in result_ids


def test_upload_filename_is_sanitized_and_manual_is_not_overwritten(client):
    test_client, upload_dir, manual_path = client
    original_manual = manual_path.read_text(encoding="utf-8")

    traversal = _upload(test_client, filename="../../evil.md")
    windows_traversal = _upload(test_client, filename=r"..\..\evil-two.txt")
    manual = _upload(test_client, filename="manual.md")

    assert traversal.status_code == 200
    assert windows_traversal.status_code == 200
    assert manual.status_code == 200
    for payload in [traversal.json(), windows_traversal.json(), manual.json()]:
        assert "/" not in payload["filename"]
        assert "\\" not in payload["filename"]
        assert (upload_dir / payload["filename"]).resolve().parent == upload_dir.resolve()
    assert manual.json()["filename"] != "manual.md"
    assert manual_path.read_text(encoding="utf-8") == original_manual


def test_repeated_upload_gets_distinct_filename_and_doc_ids(client):
    test_client, _, _ = client

    first = _upload(test_client)
    second = _upload(test_client)

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["filename"] != second.json()["filename"]
    assert set(first.json()["doc_ids"]).isdisjoint(second.json()["doc_ids"])


def test_startup_index_loads_existing_uploads_and_skips_bad_files(client):
    test_client, upload_dir, _ = client
    upload_dir.mkdir(parents=True)
    (upload_dir / "existing.md").write_text(UPLOAD_TEXT, encoding="utf-8")
    (upload_dir / "broken.md").write_bytes(b"\xff\xfe\x00\x01")
    (upload_dir / "ignored.pdf").write_text(UPLOAD_TEXT, encoding="utf-8")
    (upload_dir / "same!.md").write_text(UPLOAD_TEXT, encoding="utf-8")
    (upload_dir / "same?.md").write_text(UPLOAD_TEXT, encoding="utf-8")
    service._index = None

    health = test_client.get("/health")
    search = test_client.post(
        "/search",
        json={"query": "蓝牙耳机配对失败怎么办", "top_k": 2},
    )

    assert health.status_code == 200
    assert health.json()["chunks"] == 8
    index_ids = [item["doc_id"] for item in service.get_index()]
    assert len(index_ids) == len(set(index_ids))
    result_ids = [item["doc_id"] for item in search.json()["results"]]
    assert any(doc_id.startswith("UPLOAD-existing-md") for doc_id in result_ids)
