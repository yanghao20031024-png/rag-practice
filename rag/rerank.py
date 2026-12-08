"""给定候选文档，重新打分排序，把最相关的排到最前。

和 embedding 的区别：
- embedding 是"双塔"：问题和文档各自独立变成向量，然后比距离。快，但粗糙。
- Reranker 是"交叉编码"：问题和文档一起送进模型，逐对判断。慢，但精确。

所以用法是：先用 embedding 快速召回一批候选，再用 Reranker 精排这几个。
"""

MODEL_NAME = "BAAI/bge-reranker-base"

_RERANKER = None


def _get_reranker():
    """第一次调用时加载模型，之后复用。"""
    global _RERANKER
    if _RERANKER is None:
        from FlagEmbedding import FlagReranker

        _RERANKER = FlagReranker(MODEL_NAME, use_fp16=False)
    return _RERANKER


def rerank(
    query: str,
    docs: list[dict],
    top_k: int | None = None,
) -> list[tuple[str, float]]:
    """给候选文档重新打分排序。

    docs: [{"doc_id": str, "text": str}, ...]
    返回：[(doc_id, 分数), ...]，分数从高到低

    注意分数是 logits，不是概率，可能为负数（-10 左右表示"完全无关"）。
    """
    if not docs:
        return []

    model = _get_reranker()
    pairs = [[query, doc["text"]] for doc in docs]
    scores = model.compute_score(pairs)

    # 只有一对时，compute_score 返回单个数字而不是列表
    if isinstance(scores, (int, float)):
        scores = [scores]

    ranked = [
        (doc["doc_id"], float(score))
        for doc, score in zip(docs, scores)
    ]
    ranked.sort(key=lambda item: (-item[1], item[0]))

    return ranked[:top_k] if top_k else ranked
