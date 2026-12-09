
import chromadb
import jieba

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. 准备业务知识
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
# 2. 加载 Embedding 模型
# ==========================================

print("正在加载 BGE 模型...")

embedding_model = SentenceTransformer(
    "BAAI/bge-small-zh-v1.5"
)


# ==========================================
# 3. 连接 ChromaDB
# ==========================================

client = chromadb.PersistentClient(
    path="./bge_chroma_db"
)

collection = client.get_or_create_collection(
    name="lcj_bge_knowledge",
    metadata={"hnsw:space": "cosine"}
)

# 确保知识已经入库
embeddings = embedding_model.encode(
    documents,
    normalize_embeddings=True
).tolist()

collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=embeddings
)

print("当前知识库数量：", collection.count())


# ==========================================
# 4. 用户提出问题
# ==========================================

question = "LCJ 积分商城提示 Cart is empty，无法 Checkout。"

print("\n用户问题：", question)


# ==========================================
# 5. 第一条检索路线：向量检索
# ==========================================

query_embedding = embedding_model.encode(
    [question],
    normalize_embeddings=True
).tolist()

vector_results = collection.query(
    query_embeddings=query_embedding,
    n_results=min(3, collection.count())
)

vector_ids = vector_results["ids"][0]

print("\n========== 向量检索结果 ==========")

for rank, doc_id in enumerate(vector_ids, start=1):
    print(f"排名：{rank} | ID：{doc_id}")


# ==========================================
# 6. 第二条检索路线：BM25 关键词检索
# ==========================================

# 从 ChromaDB 获取知识库中的全部文档
all_data = collection.get(
    include=["documents"]
)

all_ids = all_data["ids"]
all_documents = all_data["documents"]

# 中文分词
tokenized_documents = [
    [word.strip().lower() for word in jieba.lcut(doc)
     if word.strip()]
    for doc in all_documents
]

# 创建 BM25 检索器
bm25 = BM25Okapi(tokenized_documents)

# 对用户问题进行分词
tokenized_question = [
    word.strip().lower()
    for word in jieba.lcut(question)
    if word.strip()
]

# 计算每条文档的 BM25 分数
bm25_scores = bm25.get_scores(tokenized_question)

# 按分数从高到低排序
bm25_results = sorted(
    zip(all_ids, all_documents, bm25_scores),
    key=lambda item: item[2],
    reverse=True
)

print("\n========== BM25 检索结果 ==========")

for rank, (doc_id, document, score) in enumerate(
    bm25_results[:3],
    start=1
):
    print(f"\n排名：{rank}")
    print("ID：", doc_id)
    print("BM25 分数：", round(float(score), 4))
    print("内容：", document)


# ==========================================
# 7. 第三步：RRF 合并两路检索结果
# ==========================================

# RRF 的常见参数
rrf_k = 60

rrf_scores = {}

# 向量检索排名参与融合
for rank, doc_id in enumerate(vector_ids, start=1):
    rrf_scores[doc_id] = (
        rrf_scores.get(doc_id, 0)
        + 1 / (rrf_k + rank)
    )

# BM25 排名参与融合
for rank, (doc_id, document, score) in enumerate(
    bm25_results[:3],
    start=1
):
    rrf_scores[doc_id] = (
        rrf_scores.get(doc_id, 0)
        + 1 / (rrf_k + rank)
    )


# 按 RRF 分数从高到低排序
final_results = sorted(
    rrf_scores.items(),
    key=lambda item: item[1],
    reverse=True
)

# 建立 ID 与文档内容的对应关系
document_map = dict(zip(all_ids, all_documents))

print("\n========== Hybrid Search 最终结果 ==========")

for rank, (doc_id, score) in enumerate(
    final_results,
    start=1
):
    print(f"\n最终排名：{rank}")
    print("知识 ID：", doc_id)
    print("RRF 分数：", round(score, 6))
    print("知识内容：", document_map[doc_id])


print("\nHybrid Search 混合检索完成！")
