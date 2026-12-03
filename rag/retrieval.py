"""给定用户问题，同时做向量检索和关键词检索，返回候选文档。"""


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
