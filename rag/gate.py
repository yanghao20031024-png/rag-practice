"""判断检索结果是否足以支撑回答，不足则拒绝。"""

# 分数线。2.0 是暂定值，Week 2 后面要根据正负样本分布重新标定。
DEFAULT_THRESHOLD = 2.0


def is_sufficient(results: list[dict], threshold: float = DEFAULT_THRESHOLD) -> bool:
    """判断检索结果是否足以回答。

    results: [{"doc_id": str, "score": float}, ...]
    返回：True 表示可以回答；False 表示应当拒答
    """
    if not results:
        return False

    # 取最高分。不假设调用方已经排好序——
    # 一旦依赖"results[0] 就是最高分"这个隐含约定，以后有人传进来没排序的列表就会静默出错。
    best = max(item["score"] for item in results)

    return best >= threshold
