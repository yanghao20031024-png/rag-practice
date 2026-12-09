
import chromadb
from sentence_transformers import SentenceTransformer
from FlagEmbedding import FlagReranker


# ==========================================
# 1. 加载 BGE Embedding 模型
# ==========================================

print("正在加载 BGE Embedding 模型...")

embedding_model = SentenceTransformer(
    "BAAI/bge-small-zh-v1.5"
)


# ==========================================
# 2. 准备业务知识
# ==========================================

documents = [
    "积分兑换商品时提示购物车为空，无法完成结算。",
    "直播结束后，日历中没有显示当天的直播数据。",
    "用户登录时提示账号或密码错误，无法正常进入系统。",
    "直播数据接口发生超时，可能导致页面无法正常显示直播数据。",
    "直播结束后，系统需要通过数据同步任务更新直播记录。",
    "后台支持修改日历页面的展示颜色和字体。"
]

ids = [
    "BUG-001",
    "BUG-002",
    "BUG-003",
    "BUG-004",
    "BUG-005",
    "BUG-006"
]


# ==========================================
# 3. 创建 ChromaDB 数据库
# ==========================================

client = chromadb.PersistentClient(
    path="./bge_chroma_db"
)

collection = client.get_or_create_collection(
    name="lcj_bge_knowledge",
    metadata={"hnsw:space": "cosine"}
)


# ==========================================
# 4. 文档向量化并入库
# ==========================================

print("\n正在生成文档向量...")

document_embeddings = embedding_model.encode(
    documents,
    normalize_embeddings=True
).tolist()

collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=document_embeddings
)

print("知识入库完成，当前知识数量：", collection.count())


# ==========================================
# 5. 接收用户问题
# ==========================================

question = "LCJ 日历跨天后，为什么没有显示当天的直播数据？"

print("\n用户问题：", question)


# ==========================================
# 6. 使用 BGE 生成查询向量
# ==========================================

query_embedding = embedding_model.encode(
    [question],
    normalize_embeddings=True
).tolist()


# ==========================================
# 7. ChromaDB 第一阶段：向量召回
# ==========================================

candidate_count = min(5, collection.count())

retrieval_results = collection.query(
    query_embeddings=query_embedding,
    n_results=candidate_count
)

candidate_documents = retrieval_results["documents"][0]
candidate_ids = retrieval_results["ids"][0]
candidate_distances = retrieval_results["distances"][0]

print("\n========== 第一阶段：向量召回 ==========")

for i, document in enumerate(candidate_documents):
    print(f"\n候选 {i + 1}")
    print("ID：", candidate_ids[i])
    print("向量距离：", round(candidate_distances[i], 4))
    print("内容：", document)


# ==========================================
# 8. 加载 BGE Reranker 模型
# ==========================================

print("\n正在加载 Reranker 模型...")

reranker = FlagReranker(
    "BAAI/bge-reranker-base",
    use_fp16=False
)


# ==========================================
# 9. 第二阶段：Reranker 重新评分
# ==========================================

sentence_pairs = [
    [question, document]
    for document in candidate_documents
]

scores = reranker.compute_score(
    sentence_pairs
)

# 确保单条结果也能统一处理
if isinstance(scores, (int, float)):
    scores = [scores]

reranked_results = sorted(
    zip(
        candidate_ids,
        candidate_documents,
        candidate_distances,
        scores
    ),
    key=lambda item: item[3],
    reverse=True
)


# ==========================================
# 10. 输出最终排序结果
# ==========================================

final_top_k = min(3, len(reranked_results))

print("\n========== 第二阶段：Reranker 重排序 ==========")

for rank, (doc_id, document, distance, score) in enumerate(
    reranked_results[:final_top_k],
    start=1
):
    print(f"\n最终排名：{rank}")
    print("知识 ID：", doc_id)
    print("Reranker 分数：", round(float(score), 4))
    print("原始向量距离：", round(float(distance), 4))
    print("知识内容：", document)


print("\nRAG 两阶段检索完成！")
