"""验证 Reranker：把 RRF 的前几名重新打分，看噪声会不会被压下去。"""

from rag.embedding import encode_one
from rag.rerank import rerank
from rag.retrieval import keyword_search, rrf_fuse, vector_search

DOCS = [
    ("BUG-001", "积分兑换商品时提示购物车为空，无法完成结算。"),
    ("BUG-002", "直播结束后，日历中没有显示当天的直播数据。"),
    ("BUG-003", "用户登录时提示账号或密码错误，无法正常进入系统。"),
    ("BUG-004", "直播数据接口发生超时，可能导致页面无法正常显示直播数据。"),
    ("BUG-005", "直播结束后，系统需要通过数据同步任务更新直播记录。"),
    ("BUG-006", "后台支持修改日历页面的展示颜色和字体。"),
]

query = "直播结束后日历没有显示当天的数据"

docs = [{"doc_id": i, "text": t} for i, t in DOCS]

query_vec = encode_one(query)
for doc in docs:
    doc["embedding"] = encode_one(doc["text"])

vec = [d for d, _ in vector_search(docs, query_vec, top_k=6)]
bm25 = [d for d, _ in keyword_search(docs, query, top_k=6)]
fused = rrf_fuse([vec, bm25])

print("RRF 融合结果（按排名）：")
for rank, (doc_id, _) in enumerate(fused, start=1):
    print(f"  {rank}. {doc_id}")

# 只把前 4 名送去精排——这就是"先粗排召回，再精排"的做法
candidates = [d for d, _ in fused[:4]]
by_id = {doc["doc_id"]: doc for doc in docs}

print("\n进入 Reranker 的候选：", candidates)

reranked = rerank(query, [by_id[c] for c in candidates])

print("\nReranker 重排后：")
for rank, (doc_id, score) in enumerate(reranked, start=1):
    print(f"  {rank}. {score:8.3f}  {doc_id}")
