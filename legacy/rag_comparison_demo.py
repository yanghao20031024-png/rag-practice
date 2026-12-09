
import math
import chromadb
import jieba

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from FlagEmbedding import FlagReranker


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
# 2. 测试集和人工标注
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

TOP_K = 3
RRF_K = 60
RERANK_CANDIDATE_COUNT = 5

# 仅用于调试输出：只对这一个问题打印 Hybrid+Reranker 的中间结果
DEBUG_HYBRID_RERANK_QUESTION = "LCJ 日历跨天后，直播数据为什么不显示？"


# ==========================================
# 3. 加载模型和知识库
# ==========================================

print("正在加载 Embedding 模型...")

embedding_model = SentenceTransformer(
    "BAAI/bge-small-zh-v1.5"
)

print("正在加载 Reranker 模型...")

reranker = FlagReranker(
    "BAAI/bge-reranker-base",
    use_fp16=False
)

client = chromadb.PersistentClient(
    path="./bge_chroma_db"
)

collection = client.get_or_create_collection(
    name="lcj_bge_knowledge",
    metadata={"hnsw:space": "cosine"}
)

# 确保知识库中的数据与本次测试一致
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
# 4. 准备 BM25 和文档映射
# ==========================================

all_data = collection.get(
    include=["documents"]
)

all_ids = all_data["ids"]
all_documents = all_data["documents"]

document_map = dict(zip(all_ids, all_documents))

tokenized_documents = [
    [
        word.strip().lower()
        for word in jieba.lcut(document)
        if word.strip()
    ]
    for document in all_documents
]

bm25 = BM25Okapi(tokenized_documents)


# ==========================================
# 5. 方案 A：向量检索
# ==========================================

def vector_search(question, top_k=3):

    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count())
    )

    return results["ids"][0]


# ==========================================
# 6. 方案 B：BM25 检索
# ==========================================

def bm25_search(question, top_k=3):

    tokenized_question = [
        word.strip().lower()
        for word in jieba.lcut(question)
        if word.strip()
    ]

    scores = bm25.get_scores(tokenized_question)

    results = sorted(
        zip(all_ids, scores),
        key=lambda item: item[1],
        reverse=True
    )

    return [
        doc_id
        for doc_id, score in results[:top_k]
    ]


# ==========================================
# 7. 公共函数：RRF 融合
# ==========================================

def rrf_search(question, retrieval_k=3, debug=False):

    vector_ids = vector_search(
        question,
        retrieval_k
    )

    bm25_ids = bm25_search(
        question,
        retrieval_k
    )

    rrf_scores = {}

    # 向量检索排名
    for rank, doc_id in enumerate(vector_ids, start=1):

        rrf_scores[doc_id] = (
            rrf_scores.get(doc_id, 0)
            + 1 / (RRF_K + rank)
        )

    # BM25 检索排名
    for rank, doc_id in enumerate(bm25_ids, start=1):

        rrf_scores[doc_id] = (
            rrf_scores.get(doc_id, 0)
            + 1 / (RRF_K + rank)
        )

    fused_results = sorted(
        rrf_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    # 仅调试：打印 RRF 融合后的候选知识列表及分数
    if debug:
        print("\n---------- [调试] RRF 融合后的候选知识列表及 RRF 分数 ----------")
        for rank, (doc_id, score) in enumerate(fused_results, start=1):
            print(
                f"{rank}. {doc_id} | RRF 分数：{float(score):.6f} | "
                f"文本：{document_map[doc_id]}"
            )
        vector_ranks = {doc_id: i for i, doc_id in enumerate(vector_ids, start=1)}
        bm25_ranks = {doc_id: i for i, doc_id in enumerate(bm25_ids, start=1)}
        print("向量检索排名：", vector_ids)
        print("BM25 检索排名：", bm25_ids)
        print("（RRF 详情）", {
            doc_id: {
                "vector_rank": vector_ranks.get(doc_id),
                "bm25_rank": bm25_ranks.get(doc_id),
                "rrf_score": float(score)
            }
            for doc_id, score in fused_results
        })

    return [
        doc_id
        for doc_id, score in fused_results
    ]


# ==========================================
# 8. 方案 C：Hybrid Search
# ==========================================

def hybrid_search(question, top_k=3):

    return rrf_search(
        question,
        retrieval_k=top_k
    )[:top_k]


# ==========================================
# 9. 方案 D：Hybrid + Reranker
# ==========================================

def hybrid_rerank_search(question, top_k=3):

    # 仅对指定问题开启调试输出，不影响检索结果
    debug = (question == DEBUG_HYBRID_RERANK_QUESTION)

    # 先通过 Hybrid 获取候选集
    fused_ids = rrf_search(
        question,
        retrieval_k=top_k,
        debug=debug
    )

    candidate_ids = fused_ids[
        :min(RERANK_CANDIDATE_COUNT, len(fused_ids))
    ]

    candidate_documents = [
        document_map[doc_id]
        for doc_id in candidate_ids
    ]

    # 仅调试：打印实际送入 Reranker 的候选知识 ID 和完整文本
    if debug:
        print("\n---------- [调试] 实际送入 Reranker 的候选知识 ----------")
        print(f"候选数量：{len(candidate_ids)}")
        for index, (doc_id, document) in enumerate(
            zip(candidate_ids, candidate_documents),
            start=1
        ):
            print(f"{index}. ID：{doc_id}")
            print(f"   完整文本：{document}")

    # 构造问题与知识的配对
    sentence_pairs = [
        [question, document]
        for document in candidate_documents
    ]

    # Reranker 重新计算相关性
    scores = reranker.compute_score(sentence_pairs)

    if isinstance(scores, (int, float)):
        scores = [scores]

    # 仅调试：打印每条候选知识的 Reranker 原始分数（与送入顺序一致）
    if debug:
        print("\n---------- [调试] Reranker 原始分数 ----------")
        for doc_id, score in zip(candidate_ids, scores):
            print(f"{doc_id} | 原始分数：{float(score):.6f}")

    reranked_results = sorted(
        zip(candidate_ids, scores),
        key=lambda item: item[1],
        reverse=True
    )

    # 仅调试：打印按 Reranker 分数降序排列后的最终结果
    if debug:
        print("\n---------- [调试] 按 Reranker 分数从高到低排列 ----------")
        for rank, (doc_id, score) in enumerate(reranked_results, start=1):
            print(
                f"{rank}. {doc_id} | Reranker 分数：{float(score):.6f} | "
                f"文本：{document_map[doc_id]}"
            )
        print(
            "最终返回结果（Top "
            f"{top_k}）：",
            [doc_id for doc_id, score in reranked_results[:top_k]]
        )

    return [
        doc_id
        for doc_id, score in reranked_results[:top_k]
    ]


# ==========================================
# 10. 检索评估指标
# ==========================================

def calculate_metrics(retrieved_ids, relevant_ids, top_k):

    retrieved_set = set(retrieved_ids)

    hit_ids = retrieved_set & relevant_ids

    recall = (
        len(hit_ids) / len(relevant_ids)
        if relevant_ids else 0
    )

    precision = (
        len(hit_ids) / len(retrieved_ids)
        if retrieved_ids else 0
    )

    return recall, precision, hit_ids


def calculate_reciprocal_rank(retrieved_ids, relevant_ids):

    for rank, doc_id in enumerate(retrieved_ids, start=1):

        if doc_id in relevant_ids:
            return 1 / rank

    return 0


def calculate_ndcg(retrieved_ids, relevance_scores, top_k):

    dcg = 0

    for rank, doc_id in enumerate(retrieved_ids[:top_k], start=1):

        relevance = relevance_scores.get(doc_id, 0)

        gain = (
            2 ** relevance - 1
        ) / math.log2(rank + 1)

        dcg += gain

    ideal_scores = sorted(
        relevance_scores.values(),
        reverse=True
    )[:top_k]

    idcg = 0

    for rank, relevance in enumerate(ideal_scores, start=1):

        gain = (
            2 ** relevance - 1
        ) / math.log2(rank + 1)

        idcg += gain

    if idcg == 0:
        return 0

    return dcg / idcg


# ==========================================
# 11. 四种检索方案
# ==========================================

retrieval_methods = {
    "Vector": vector_search,
    "BM25": bm25_search,
    "Hybrid": hybrid_search,
    "Hybrid+Reranker": hybrid_rerank_search
}


# ==========================================
# 12. 执行统一评估
# ==========================================

all_metrics = {}

print("\n========== 四种 RAG 检索方案对比 ==========")

for method_name, search_function in retrieval_methods.items():

    recall_list = []
    precision_list = []
    mrr_list = []
    ndcg_list = []

    print(f"\n\n========== {method_name} ==========")

    for index, test_case in enumerate(test_cases, start=1):

        question = test_case["question"]
        relevant_ids = test_case["relevant_ids"]

        retrieved_ids = search_function(
            question,
            TOP_K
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

        print(f"\n测试问题 {index}：{question}")
        print("检索结果：", retrieved_ids)
        print("命中知识：", sorted(hit_ids))
        print(f"Recall@{TOP_K}：{recall:.2%}")
        print(f"Precision@{TOP_K}：{precision:.2%}")
        print(f"RR：{rr:.4f}")
        print(f"NDCG@{TOP_K}：{ndcg:.4f}")

    # 计算当前方案的平均指标
    all_metrics[method_name] = {
        "Recall": sum(recall_list) / len(recall_list),
        "Precision": sum(precision_list) / len(precision_list),
        "MRR": sum(mrr_list) / len(mrr_list),
        "NDCG": sum(ndcg_list) / len(ndcg_list)
    }


# ==========================================
# 13. 输出最终对比表
# ==========================================

print("\n\n========== 四种方案整体评估对比 ==========")

print(
    f"{'方案':<22}"
    f"{'Recall@3':<14}"
    f"{'Precision@3':<16}"
    f"{'MRR@3':<14}"
    f"{'NDCG@3':<14}"
)

print("-" * 80)

for method_name, metrics in all_metrics.items():

    print(
        f"{method_name:<22}"
        f"{metrics['Recall']:<14.2%}"
        f"{metrics['Precision']:<16.2%}"
        f"{metrics['MRR']:<14.2%}"
        f"{metrics['NDCG']:<14.2%}"
    )

print("\n四种 RAG 检索方案对比完成！")
