"""判断检索结果是否足以支撑回答，不足则拒绝。"""

# 分数线。全项目唯一来源——所有脚本都从这里 import，不要各写一份。
#
# 标定依据（2026-12-09，22 条样本，by_heading 切法）：
#   正样本最低分 2.862，负样本最高分 2.970，两者重叠，不存在完美阈值。
#   取 2.5 的理由：正样本 0 误拒；代价是"用户积分丢失"这类擦边问题会被放行，
#   由第二道 LLM 审查兜住。
#   不取 3.0 的理由：会误拒 3 条"问怎么办"型的正样本，而那正是最需要帮助的用户。
DEFAULT_THRESHOLD = 2.5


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
