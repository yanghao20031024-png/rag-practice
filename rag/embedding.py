

# embedding.py
"""给定一段文本，转换成向量表示，返回向量列表。"""


MODEL_NAME = "BAAI/bge-small-zh-v1.5"

_MODEL = None


def _get_model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer

        _MODEL = SentenceTransformer(MODEL_NAME)
    return _MODEL


def encode(texts: list[str], normalize: bool = True) -> list[list[float]]:
    """给定一批文本，返回向量列表。"""
    if not texts:
        return[]
    model=_get_model()
    vectors=model.encode(
        texts,
        normalize_embeddings=normalize
    )
    return vectors.tolist()
def encode_one(text: str) -> list[float]:
    """给定一段文本，返回单条向量（512 维）。"""
    vectors = encode([text])
    return vectors[0] if vectors else []
