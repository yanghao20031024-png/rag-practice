"""给定用户问题，串起切分、检索、融合、重排、门控，返回最终答案。"""



def retrieve(query: str, top_k: int = 5) -> list[dict]:
    """检索入口。

    返回：[{"doc_id": str, "text": str, "score": float}, ...]
    """
    raise NotImplementedError("Week 2 再实现")