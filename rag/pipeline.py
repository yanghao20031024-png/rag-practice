"""给定用户问题，串起切分、检索、融合、重排、门控，返回最终答案。

本模块只负责"流程编排"，不实现任何具体算法——
切分在 chunking，向量在 embedding，检索在 retrieval，重排在 rerank，判断在 gate。

链路：
    原始文档 → 切块 → 算向量 →（向量检索 + BM25）→ RRF 融合 → Reranker 精排 → 门控
"""

from rag.chunking import split
from rag.embedding import encode_one
from rag.gate import DEFAULT_THRESHOLD, is_sufficient
from rag.rerank import rerank
from rag.retrieval import keyword_search, rrf_fuse, vector_search


def build_index(raw_docs: list[dict]) -> list[dict]:
    """把原始文档切块并算好向量，得到可检索的知识库。

    raw_docs: [{"doc_id": str, "text": str}, ...]
    返回：     [{"doc_id": str, "text": str, "source": str, "embedding": list[float]}, ...]

    切块后 doc_id 的规则：
    - 只切出 1 块（短文档）→ 沿用原 doc_id
    - 切出多块（长文档）  → 变成 "原id#0"、"原id#1" ...
    这样短文档的 id 不会变，方便和旧结果对照。
    """
    index: list[dict] = []

    for doc in raw_docs:
        chunks = split(doc["text"])

        if len(chunks) == 1:
            index.append(
                {
                    "doc_id": doc["doc_id"],
                    "text": chunks[0],
                    "source": doc["doc_id"],
                }
            )
        else:
            for i, chunk in enumerate(chunks):
                index.append(
                    {
                        "doc_id": f"{doc['doc_id']}#{i}",
                        "text": chunk,
                        "source": doc["doc_id"],
                    }
                )

    # 统一算向量（延迟加载的模型在这里才真正被用上）
    for item in index:
        item["embedding"] = encode_one(item["text"])

    return index


def retrieve(
    query: str,
    index: list[dict],
    candidate_count: int = 4,
) -> list[dict]:
    """检索：问题 → 候选文档（已按 Reranker 分数排序）。

    返回：[{"doc_id": str, "text": str, "score": float}, ...]
    """
    if not index:
        return []

    query_vec = encode_one(query)

    vector_ids = [doc_id for doc_id, _ in vector_search(index, query_vec, candidate_count)]
    keyword_ids = [doc_id for doc_id, _ in keyword_search(index, query, candidate_count)]

    fused_ids = [doc_id for doc_id, _ in rrf_fuse([vector_ids, keyword_ids])]

    by_id = {item["doc_id"]: item for item in index}
    candidates = [by_id[doc_id] for doc_id in fused_ids[:candidate_count]]

    ranked = rerank(query, candidates)

    return [
        {"doc_id": doc_id, "text": by_id[doc_id]["text"], "score": score}
        for doc_id, score in ranked
    ]


def run(
    query: str,
    index: list[dict],
    threshold: float = DEFAULT_THRESHOLD,
) -> dict:
    """完整链路：问题 → 检索 → 精排 → 门控。

    返回：
    {
        "status": "ok" | "insufficient",
        "results": [...],
        "message": str,
    }

    注意：这里只到"能不能答"为止，真正生成答案是下一步的事。
    先判断证据够不够，再决定要不要调大模型——顺序反了就会先花钱再拒答。
    """
    results = retrieve(query, index)

    if not is_sufficient(results, threshold=threshold):
        return {
            "status": "insufficient",
            "results": results,
            "message": "知识库里没有足够证据回答这个问题，建议补充知识或转人工。",
        }

    return {
        "status": "ok",
        "results": results,
        "message": "证据充分，可以进入生成环节（尚未实现）。",
    }
