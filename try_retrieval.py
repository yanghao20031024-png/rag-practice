"""验证两路检索 + RRF：拿基线的同一道题重跑，看能否复现。"""

from rag.embedding import encode_one
from rag.retrieval import keyword_search, rrf_fuse, vector_search

DOCS = [
    ("BUG-001", "积分兑换商品时提示购物车为空，无法完成结算。", "积分商城"),
    ("BUG-002", "直播结束后，日历中没有显示当天的直播数据。", "直播日历"),
    ("BUG-003", "用户登录时提示账号或密码错误，无法正常进入系统。", "用户系统"),
    ("BUG-004", "直播数据接口发生超时，可能导致页面无法正常显示直播数据。", "直播日历"),
    ("BUG-005", "直播结束后，系统需要通过数据同步任务更新直播记录。", "直播日历"),
    ("BUG-006", "后台支持修改日历页面的展示颜色和字体。", "直播日历"),
]

query = "直播结束后日历没有显示当天的数据"

docs = [
    {"doc_id": doc_id, "text": text, "module": module}
    for doc_id, text, module in DOCS
]

query_vec = encode_one(query)
for doc in docs:
    doc["embedding"] = encode_one(doc["text"])

vec = vector_search(docs, query_vec, top_k=6)
bm25 = keyword_search(docs, query, top_k=6)

print("向量检索：")
for doc_id, score in vec:
    print(f"  {score:8.4f}  {doc_id}")

print("\nBM25 检索：")
for doc_id, score in bm25:
    print(f"  {score:8.4f}  {doc_id}")

fused = rrf_fuse([[d for d, _ in vec], [d for d, _ in bm25]])
print("\nRRF 融合：")
for doc_id, score in fused:
    print(f"  {score:.6f}  {doc_id}")
