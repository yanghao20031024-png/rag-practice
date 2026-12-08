"""给定用户问题，同时做向量检索和关键词检索，返回候选文档。

三种检索方式都在这里：
- vector_search  : 语义检索（向量距离）
- keyword_search : 关键词检索（BM25）
- rrf_fuse       : 把两路结果融合成一个排名

说明：这里用内存里的 docs 做检索，方便看清每一步。
生产环境换成 ChromaDB，只需要替换 vector_search 的内部实现，接口不变。
"""


def _dot(a: list[float], b: list[float]) -> float:
    """向量点积。向量已归一化，所以点积等于余弦相似度。"""
    return sum(x * y for x, y in zip(a, b))


def vector_search(
    docs: list[dict],
    query_vec: list[float],
    top_k: int = 5,
) -> list[tuple[str, float]]:
    """语义检索：按余弦相似度排序。

    docs: [{"doc_id": str, "text": str, "embedding": list[float]}, ...]
    返回：[(doc_id, 相似度), ...]，相似度从高到低
    """
    ranked = [
        (doc["doc_id"], _dot(query_vec, doc["embedding"]))
        for doc in docs
    ]
    # 分数降序，同分按 doc_id 升序（保证结果可复现）
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked[:top_k]


def keyword_search(
    docs: list[dict],
    query: str,
    top_k: int = 5,
) -> list[tuple[str, float]]:
    """关键词检索：BM25。

    BM25 需要整个语料算 IDF，所以每次都从全部 docs 重新构建索引。
    文档量小的时候没问题；上万条时应该在建库阶段算好并缓存。
    """
    import jieba
    from rank_bm25 import BM25Okapi

    corpus = [
        [word for word in jieba.lcut(doc["text"]) if word.strip()]
        for doc in docs
    ]
    bm25 = BM25Okapi(corpus)

    tokens = [word for word in jieba.lcut(query) if word.strip()]
    scores = bm25.get_scores(tokens)

    ranked = [
        (doc["doc_id"], float(score))
        for doc, score in zip(docs, scores)
    ]
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked[:top_k]


def rrf_fuse(rank_lists: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """倒数排名融合（RRF）：把多路召回的排名合并成一个排名。

    输入：[[向量召回的 id 列表], [BM25 召回的 id 列表]]，各自按排名排列
    返回：[(id, 融合分数), ...]，分数从高到低

    为什么用 1/(k+rank) 而不是直接加原始分数：
    向量分数在 0~1，BM25 分数可能是 0~30，尺度不同，直接相加等于让 BM25 独占。

    为什么 k=60：
    经验值。k 越大，第 1 名和第 10 名的差距被压得越平，融合越"民主"；
    k 越小，越偏向某一路的头部结果。
    """

    scores: dict[str, float] = {}

    for ids in rank_lists:
        for rank, doc_id in enumerate(ids, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
