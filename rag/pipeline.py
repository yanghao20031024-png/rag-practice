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


def build_index(
    raw_docs: list[dict],
    splitter=split,
) -> list[dict]:
    """把原始文档切块并算好向量，得到可检索的知识库。

    raw_docs: [{"doc_id": str, "text": str}, ...]
    splitter: 切块函数，默认按字数切；传 split_by_heading 则按标题切
    返回：     [{"doc_id": str, "text": str, "source": str, "embedding": list[float]}, ...]

    切块后 doc_id 的规则：
    - 只切出 1 块（短文档）→ 沿用原 doc_id
    - 切出多块（长文档）  → 变成 "原id#0"、"原id#1" ...
    这样短文档的 id 不会变，方便和旧结果对照。
    """
    index: list[dict] = []

    for doc in raw_docs:
        chunks = splitter(doc["text"])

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


# 分级门控的分界线：分数高于此值直接放行，不再调用 LLM 复核。
# 依据：实测正样本中，≥4.0 的 11 条全部被 LLM 判为"能回答"，
# 对这 11 条做复核等于白花钱。
DEFAULT_REVIEW_BELOW = 4.0


def run(
    query: str,
    index: list[dict],
    threshold: float = DEFAULT_THRESHOLD,
    checker=None,
    review_below: float | None = DEFAULT_REVIEW_BELOW,
) -> dict:
    """完整链路：问题 → 检索 → 精排 → 门控（分数闸 + 可选证据审查）。

    checker:       可选的证据审查函数，签名 (query, results) -> {"can_answer", "reason"}
    review_below:  只有最高分低于该值时才调用 checker；传 None 表示每次过线都复核

    分级的意义：
    分数 7.3 这种明确相关的，复核也是白花一次 API 调用；
    真正需要判断的是 2.5~4.0 这段擦边区。

    返回：
    {
        "status": "ok" | "insufficient",
        "stage": "score" | "llm" | None,   在哪一道闸被拦下
        "results": [...],
        "reason": str,
        "reviewed": bool,                  是否调用了 LLM 复核
    }
    """
    results = retrieve(query, index)

    # 第一道：分数闸。便宜，宁可放进来
    if not is_sufficient(results, threshold=threshold):
        return {
            "status": "insufficient",
            "stage": "score",
            "results": results,
            "reason": "检索分数不足，直接拒绝（未调用大模型）",
            "reviewed": False,
        }

    # 第二道：证据审查。只对擦边区调用，高分直接信任分数闸
    reviewed = False
    if checker is not None:
        best_score = results[0]["score"]
        needs_review = review_below is None or best_score < review_below

        if needs_review:
            reviewed = True
            verdict = checker(query, results)
            if not verdict["can_answer"]:
                return {
                    "status": "insufficient",
                    "stage": "llm",
                    "results": results,
                    "reason": f"证据审查未通过：{verdict['reason']}",
                    "reviewed": True,
                }

    return {
        "status": "ok",
        "stage": None,
        "results": results,
        "reason": "证据充分，可以进入生成环节（尚未实现）",
        "reviewed": reviewed,
    }
