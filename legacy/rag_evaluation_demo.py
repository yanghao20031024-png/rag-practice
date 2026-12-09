
import chromadb
import jieba

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. 准备知识库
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
# 2. 准备测试集和人工标准答案
# ==========================================

test_cases = [
    {
        "question": "积分商城提示购物车为空，无法结算",
        "relevant_ids": {"BUG-001"},
        "relevance_scores": {
            "BUG-001": 2
        }
    },
    {
        "question": "LCJ 日历跨天后，直播数据为什么不显示？",
        "relevant_ids": {"BUG-002", "BUG-005"},
        "relevance_scores": {
            "BUG-002": 2,
            "BUG-005": 1
        }
    },
    {
        "question": "用户登录时提示账号或密码错误，无法进入系统",
        "relevant_ids": {"BUG-003"},
        "relevance_scores": {
            "BUG-003": 2
        }
    }
]

# 每次取前 3 条检索结果进行评估
TOP_K = 3


# ==========================================
# 3. 加载 Embedding 模型
# ==========================================

print("正在加载 BGE 模型...")

embedding_model = SentenceTransformer(
    "BAAI/bge-small-zh-v1.5"
)


# ==========================================
# 4. 连接 ChromaDB 并准备知识
# ==========================================

client = chromadb.PersistentClient(
    path="./bge_chroma_db"
)

collection = client.get_or_create_collection(
    name="lcj_bge_knowledge",
    metadata={"hnsw:space": "cosine"}
)

embeddings = embedding_model.encode(
    documents,
    normalize_embeddings=True
).tolist()

collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=embeddings
)

print("知识库数量：", collection.count())


# ==========================================
# 5. 准备 BM25 检索器
# ==========================================

all_data = collection.get(
    include=["documents"]
)

all_ids = all_data["ids"]
all_documents = all_data["documents"]

tokenized_documents = [
    [
        word.strip().lower()
        for word in jieba.lcut(document)
        if word.strip()
    ]
    for document in all_documents
]

bm25 = BM25Okapi(tokenized_documents)

document_map = dict(zip(all_ids, all_documents))


# ==========================================
# 6. 定义 Hybrid Search 检索函数
# ==========================================

def hybrid_search(question, top_k=3):

    # 向量检索
    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    ).tolist()

    vector_results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count())
    )

    vector_ids = vector_results["ids"][0]

    # BM25 检索
    tokenized_question = [
        word.strip().lower()
        for word in jieba.lcut(question)
        if word.strip()
    ]

    bm25_scores = bm25.get_scores(tokenized_question)

    bm25_results = sorted(
        zip(all_ids, bm25_scores),
        key=lambda item: item[1],
        reverse=True
    )

    bm25_ids = [
        doc_id
        for doc_id, score in bm25_results[:top_k]
    ]

    # RRF 融合
    rrf_k = 60
    rrf_scores = {}

    for rank, doc_id in enumerate(vector_ids, start=1):
        rrf_scores[doc_id] = (
            rrf_scores.get(doc_id, 0)
            + 1 / (rrf_k + rank)
        )

    for rank, doc_id in enumerate(bm25_ids, start=1):
        rrf_scores[doc_id] = (
            rrf_scores.get(doc_id, 0)
            + 1 / (rrf_k + rank)
        )

    fused_results = sorted(
        rrf_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    return [
        doc_id
        for doc_id, score in fused_results[:top_k]
    ]


# ==========================================
# 7. 计算 Recall@K 和 Precision@K
# ==========================================

def calculate_metrics(retrieved_ids, relevant_ids, top_k):

    retrieved_set = set(retrieved_ids)

    # 找出检索结果与标准答案的交集
    hit_ids = retrieved_set & relevant_ids

    # 找回了多少条真正相关的知识
    recall = len(hit_ids) / len(relevant_ids)

    # 检索结果中有多少条真正相关
    precision = len(hit_ids) / top_k

    return recall, precision, hit_ids
def calculate_reciprocal_rank(retrieved_ids, relevant_ids):

    for rank, doc_id in enumerate(retrieved_ids, start=1):

        if doc_id in relevant_ids:
            return 1 / rank

    # 没有找到任何相关知识
    return 0
import math


def calculate_ndcg(retrieved_ids, relevance_scores, top_k):

    # 计算实际检索排序的 DCG
    dcg = 0

    for rank, doc_id in enumerate(retrieved_ids[:top_k], start=1):

        relevance = relevance_scores.get(doc_id, 0)

        gain = (2 ** relevance - 1) / math.log2(rank + 1)

        dcg += gain

    # 计算理想排序的 IDCG
    ideal_scores = sorted(
        relevance_scores.values(),
        reverse=True
    )[:top_k]

    idcg = 0

    for rank, relevance in enumerate(ideal_scores, start=1):

        gain = (2 ** relevance - 1) / math.log2(rank + 1)

        idcg += gain

    if idcg == 0:
        return 0

    return dcg / idcg

# ==========================================
# 8. 执行评估
# ==========================================

recall_list = []
precision_list = []
mrr_list = []
ndcg_list = []
print("\n========== RAG 检索评估开始 ==========")

for index, test_case in enumerate(test_cases, start=1):

    question = test_case["question"]
    relevant_ids = test_case["relevant_ids"]

    retrieved_ids = hybrid_search(
        question,
        top_k=TOP_K
    )

    recall, precision, hit_ids = calculate_metrics(
        retrieved_ids,
        relevant_ids,
        TOP_K
        
    )
    rr = calculate_reciprocal_rank(
    retrieved_ids,
    relevant_ids
)
    ndcg = calculate_ndcg(
    retrieved_ids,
    test_case["relevance_scores"],
    TOP_K
)
    recall_list.append(recall)
    precision_list.append(precision)
    mrr_list.append(rr)
    ndcg_list.append(ndcg)
    print(f"\n========== 测试问题 {index} ==========")
    print("问题：", question)
    print("标准答案：", sorted(relevant_ids))
    print("实际检索：", retrieved_ids)
    print("成功命中：", sorted(hit_ids))

    print(f"Recall@{TOP_K}：{recall:.2%}")
    print(f"Precision@{TOP_K}：{precision:.2%}")
    print(f"RR：{rr:.4f}")


# ==========================================
# 9. 计算整体平均指标
# ==========================================

average_recall = sum(recall_list) / len(recall_list)

average_precision = (
    sum(precision_list) / len(precision_list)
)
average_mrr = sum(mrr_list) / len(mrr_list)
average_ndcg = sum(ndcg_list) / len(ndcg_list)
print("\n========== 整体评估结果 ==========")

print(f"平均 Recall@{TOP_K}：{average_recall:.2%}")
print(f"平均 Precision@{TOP_K}：{average_precision:.2%}")
print(f"平均 MRR@{TOP_K}：{average_mrr:.2%}")
print("\nRAG 检索评估完成！")
print(f"平均 NDCG@{TOP_K}：{average_ndcg:.2%}")

