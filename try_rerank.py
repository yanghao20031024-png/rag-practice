"""对比两把尺子：嵌入相似度 vs Reranker 分数。

嵌入相似度 = 两个向量各自独立算出来后比距离（双塔）。
Reranker      = 问题和文档一起送进模型，逐对打分（交叉编码）。
"""

from FlagEmbedding import FlagReranker

from rag.embedding import encode_one


def dot(a, b):
    """向量已归一化，点积即余弦相似度。"""
    return sum(x * y for x, y in zip(a, b))


query = "购物车为空，无法结算"

docs = [
    "结算时提示购物车为空",      # 真正相关
    "直播结束后日历没有数据",    # 同领域，不同模块
    "今天中午吃什么",            # 完全无关
]

# 第一把尺子：嵌入相似度
qv = encode_one(query)

# 第二把尺子：Reranker
reranker = FlagReranker("BAAI/bge-reranker-base", use_fp16=False)
rerank_scores = reranker.compute_score([[query, d] for d in docs])

print(f"{'嵌入相似度':>10}  {'Reranker':>10}  文档")
print("-" * 60)
for doc, rs in zip(docs, rerank_scores):
    sim = dot(qv, encode_one(doc))
    print(f"{sim:10.3f}  {float(rs):10.3f}  {doc}")
