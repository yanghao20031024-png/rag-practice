import re
import os
import json

import chromadb
import jieba

from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from FlagEmbedding import FlagReranker


# ==========================================
# 1. DeepSeek LLM 配置
# ==========================================

load_dotenv()

api_key = os.getenv("DEEPSEEK_API_KEY")

if not api_key:
    raise ValueError(
        "没有读取到 DEEPSEEK_API_KEY，请检查项目根目录下的 .env 文件"
    )

llm_client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com"
)

ALLOWED_MODULES = [
    "积分商城",
    "直播日历",
    "用户系统",
    "其他"
]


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

metadata_list = [
    {"module": "积分商城", "type": "购物车", "severity": "高"},
    {"module": "直播日历", "type": "数据显示", "severity": "高"},
    {"module": "用户系统", "type": "登录", "severity": "中"},
    {"module": "直播日历", "type": "接口异常", "severity": "中"},
    {"module": "直播日历", "type": "数据同步", "severity": "中"},
    {"module": "直播日历", "type": "页面配置", "severity": "低"},
]

# 本次测试问题：同时涉及两个业务模块
question = (
    "购物车结算失败，提示购物车为空，"
    "同时直播结束后日历没有显示当天的数据。"
)


# ==========================================
# 3. 加载 Embedding 和 Reranker 模型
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

document_embeddings = embedding_model.encode(
    documents,
    normalize_embeddings=True
).tolist()

collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=document_embeddings,
    metadatas=metadata_list
)

print("\n知识库数量：", collection.count())


# ==========================================
# 5. Query Decomposition：查询分解
# ==========================================

def split_query(question):
    """
    将包含多个独立意图的问题拆分成多个子问题。
    当前使用规则拆分。
    """

    separators = ["以及", "并且", "同时"]

    queries = [question]

    for separator in separators:
        new_queries = []

        for item in queries:
            parts = item.split(separator)

            for part in parts:
                part = part.strip(" ，。；;")

                if part:
                    new_queries.append(part)

        queries = new_queries

    return queries


sub_queries = split_query(question)

print("\n========== Query Decomposition ==========")

for index, sub_query in enumerate(sub_queries, start=1):
    print(f"子问题 {index}：{sub_query}")


# ==========================================
# 6. LLM Routing：大语言模型路由
# ==========================================

def route_metadata(query):
    """
    调用 DeepSeek 判断子问题涉及的业务模块。
    返回模块列表、判断理由和 ChromaDB 过滤条件。
    """

    response = llm_client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {
                "role": "system",
     
"content": """
你是企业内部业务系统的问题分类助手。

你的任务是根据企业知识库的业务模块划分，
判断用户问题涉及哪些模块。

【模块定义】

1. 积分商城：
   包括积分兑换商品、商品兑换、购物车、
   购物车为空、商品结算、积分消费等问题。

2. 直播日历：
   包括直播记录、直播数据展示、日历数据、
   直播结束后数据未显示、直播数据同步、
   日历页面异常等问题。

3. 用户系统：
   包括用户登录、账号密码错误、
   用户身份验证、登录权限等问题。

4. 其他：
   只有当问题确实不属于以上三个模块时，
   才能归类为其他。

【判断规则】

1. 必须按照上述企业业务模块定义分类，
   不要按照通用电商系统的分类习惯判断。

2. 即使用户没有明确说出模块名称，
   也要根据具体业务内容识别模块。

3. 一个问题可以涉及多个模块，
   必须分别识别每个独立的业务问题。

4. 不要因为问题描述不完整，
   就直接归类为其他。

5. 如果确实无法判断模块，modules 输出空数组。

【示例】

问题：购物车结算失败，提示购物车为空。
结果：积分商城

问题：积分兑换商品时无法完成结算。
结果：积分商城

问题：直播结束后，日历没有显示当天的数据。
结果：直播日历

问题：用户登录时提示账号或密码错误。
结果：用户系统

问题：用户登录时提示账号异常，同时直播日历也没有显示昨天的数据。
结果：用户系统、直播日历

【输出要求】

只能选择以下模块：
积分商城、直播日历、用户系统、其他。

严格按照 JSON 格式输出：
{
    "modules": ["模块名称"],
    "reason": "判断理由"
}

不要输出 JSON 以外的内容。
"""

            },
            {
                "role": "user",
                "content": query
            }
        ],
        response_format={"type": "json_object"},
        stream=False
    )

    content = response.choices[0].message.content

    if not content:
        raise ValueError("DeepSeek 没有返回有效内容")

    result = json.loads(content)

    modules = result.get("modules", [])

    if not isinstance(modules, list):
        raise ValueError("modules 必须是列表")

    invalid_modules = [
        module
        for module in modules
        if not isinstance(module, str)
        or module not in ALLOWED_MODULES
    ]

    if invalid_modules:
        raise ValueError(
            f"模型返回了不允许的模块：{invalid_modules}"
        )

    # 去重
    modules = list(dict.fromkeys(modules))

    # 根据模块数量生成过滤条件
    if not modules:
        query_filter = None

    elif len(modules) == 1:
        query_filter = {
            "module": modules[0]
        }

    else:
        query_filter = {
            "$or": [
                {"module": module}
                for module in modules
            ]
        }

    return {
        "modules": modules,
        "reason": result.get("reason", ""),
        "query_filter": query_filter
    }


# ==========================================
# 7. 单个 Query 的完整 RAG 检索流程
# ==========================================

def run_retrieval(query):

    print("\n")
    print("=" * 55)
    print("当前子问题：", query)
    print("=" * 55)

    # --------------------------------------
    # 7.1 LLM Routing：识别模块
    # --------------------------------------

    try:
        route_result = route_metadata(query)

    except Exception as e:
        print("LLM 路由异常：", str(e))
        print("启动全库检索兜底")

        route_result = {
            "modules": [],
            "reason": "LLM 路由失败，回退全库检索",
            "query_filter": None
        }

    query_filter = route_result["query_filter"]

    print("\n========== LLM 路由结果 ==========")
    print("识别模块：", route_result["modules"])
    print("判断理由：", route_result["reason"])
    print("检索过滤条件：", query_filter)

    if query_filter is None:
        print("检索策略：全库检索")
    else:
        print("检索策略：按照识别出的模块进行过滤")

    # --------------------------------------
    # 7.2 向量检索
    # --------------------------------------

    query_embedding = embedding_model.encode(
        [query],
        normalize_embeddings=True
    ).tolist()

    vector_results = collection.query(
        query_embeddings=query_embedding,
        n_results=5,
        where=query_filter
    )

    vector_ids = vector_results["ids"][0]

    print("\n========== 向量检索 ==========")

    for rank, doc_id in enumerate(vector_ids, start=1):
        print(f"排名：{rank} | ID：{doc_id}")

    # --------------------------------------
    # 7.3 BM25 关键词检索
    # --------------------------------------

    all_data = collection.get(
        where=query_filter,
        include=["documents"]
    )

    all_ids = all_data["ids"]
    all_documents = all_data["documents"]

    print("\n========== BM25 检索 ==========")

    if not all_documents:
        print("当前过滤条件下没有知识，无法执行 BM25")
        return []

    tokenized_documents = [
        [
            word.strip().lower()
            for word in jieba.lcut(document)
            if word.strip()
        ]
        for document in all_documents
    ]

    bm25 = BM25Okapi(tokenized_documents)

    tokenized_question = [
        word.strip().lower()
        for word in jieba.lcut(query)
        if word.strip()
    ]

    bm25_scores = bm25.get_scores(tokenized_question)

    bm25_results = sorted(
        zip(all_ids, all_documents, bm25_scores),
        key=lambda item: item[2],
        reverse=True
    )

    bm25_top_ids = [
        doc_id
        for doc_id, document, score in bm25_results[:5]
    ]

    for rank, (doc_id, document, score) in enumerate(
        bm25_results[:5],
        start=1
    ):
        print(
            f"排名：{rank} | ID：{doc_id} "
            f"| BM25分数：{float(score):.4f}"
        )

    # --------------------------------------
    # 7.4 RRF 倒数排名融合
    # --------------------------------------

    rrf_k = 60

    rrf_scores = {}

    for rank, doc_id in enumerate(vector_ids, start=1):
        rrf_scores[doc_id] = (
            rrf_scores.get(doc_id, 0)
            + 1 / (rrf_k + rank)
        )

    for rank, doc_id in enumerate(bm25_top_ids, start=1):
        rrf_scores[doc_id] = (
            rrf_scores.get(doc_id, 0)
            + 1 / (rrf_k + rank)
        )

    fused_results = sorted(
        rrf_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    print("\n========== RRF 融合结果 ==========")

    for rank, (doc_id, score) in enumerate(
        fused_results,
        start=1
    ):
        print(
            f"排名：{rank} | ID：{doc_id} "
            f"| RRF分数：{score:.6f}"
        )

    # --------------------------------------
    # 7.5 召回诊断
    # --------------------------------------

    print("\n========== 召回诊断 ==========")

    print("Vector 召回：", vector_ids)
    print("BM25 召回：", bm25_top_ids)
    print(
        "RRF 召回：",
        [doc_id for doc_id, score in fused_results]
    )

    print("BUG-001 是否进入 Vector：", "BUG-001" in vector_ids)
    print("BUG-001 是否进入 BM25：", "BUG-001" in bm25_top_ids)

    print("BUG-002 是否进入 Vector：", "BUG-002" in vector_ids)
    print("BUG-002 是否进入 BM25：", "BUG-002" in bm25_top_ids)

    # --------------------------------------
    # 7.6 准备 Reranker 候选文档
    # --------------------------------------

    rerank_candidate_count = min(
        5,
        len(fused_results)
    )

    candidate_ids = [
        doc_id
        for doc_id, score in fused_results[:rerank_candidate_count]
    ]

    document_map = dict(zip(all_ids, all_documents))

    candidate_documents = [
        document_map[doc_id]
        for doc_id in candidate_ids
    ]

    print(
        "\n交给 Reranker 的候选数量：",
        len(candidate_documents)
    )

    if not candidate_documents:
        print("没有候选知识，跳过 Reranker")
        return []

    # --------------------------------------
    # 7.7 Reranker 重排序
    # --------------------------------------

    sentence_pairs = [
        [query, document]
        for document in candidate_documents
    ]

    rerank_scores = reranker.compute_score(sentence_pairs)

    if isinstance(rerank_scores, (int, float)):
        rerank_scores = [rerank_scores]

    reranked_results = sorted(
        zip(
            candidate_ids,
            candidate_documents,
            rerank_scores
        ),
        key=lambda item: item[2],
        reverse=True
    )

    print("\n========== Reranker 最终排序 ==========")

    for rank, (doc_id, document, score) in enumerate(
        reranked_results,
        start=1
    ):
        print(f"\n最终排名：{rank}")
        print("知识 ID：", doc_id)
        print("Reranker 分数：", round(float(score), 4))
        print("知识内容：", document)

    return reranked_results


# ==========================================
# 8. 分别执行每个子问题的检索
# ==========================================

all_query_results = {}

for sub_query in sub_queries:

    results = run_retrieval(sub_query)

    all_query_results[sub_query] = results


# ==========================================
# 9. 汇总所有子问题的检索结果
# ==========================================

print("\n")
print("=" * 55)
print("多 Query 检索汇总")
print("=" * 55)

for sub_query, results in all_query_results.items():

    print("\n子问题：", sub_query)

    if not results:
        print("没有检索到候选知识")
        continue

    for rank, (doc_id, document, score) in enumerate(
        results,
        start=1
    ):
        print(
            f"排名：{rank} | ID：{doc_id} "
            f"| Reranker分数：{float(score):.4f}"
        )

print("\nLLM Routing + Query Decomposition + Hybrid RAG 完成！")
# ==========================================
# Hard Negative：困难负样本检索测试
# ==========================================
# ==========================================
# Evidence Gate：证据门控
# ==========================================

def evidence_gate(results, threshold=0.0):

    # 1. 检查是否有检索结果
    if not results:
        print("\n========== Evidence Gate ==========")
        print("没有检索到任何知识")
        print("判断结果：证据不足，拒绝回答")
        return False

    # 2. 获取 Reranker 排名第一的知识
    doc_id, document, score = results[0]

    # 3. 判断分数是否达到实验阈值
    print("\n========== Evidence Gate ==========")
    print("最佳知识 ID：", doc_id)
    print("最佳知识分数：", score)
    print("当前实验阈值：", threshold)

    if float(score) >= threshold:
        print("判断结果：证据通过")
        print("允许进入后续 LLM 回答环节")
        return True

    else:
        print("判断结果：证据不足")
        print("拒绝确定性回答，建议补充知识或转人工")
        return False

# ==========================================
# Evidence Sufficiency Check
# 证据充分性检查
# ==========================================


def evidence_sufficiency_check(query, results):
    """
    使用 LLM 判断检索到的知识是否足以支持回答。
    """

    # 1. 没有检索结果，直接拒绝
    if not results:
        return {
            "sufficient": False,
            "reason": "没有检索到知识"
        }

    # 2. 提取前三条候选知识
    evidence_list = []

    for doc_id, document, score in results[:3]:
        evidence_list.append({
            "id": doc_id,
            "content": document,
            "score": float(score)
        })

    # 3. 构造审查内容
    evidence_text = json.dumps(
        evidence_list,
        ensure_ascii=False
    )

    # 4. 构造 Prompt（提示词）
    prompt = """
你是一个企业知识库证据审查员。

请判断知识库中的证据是否足以支持回答用户问题。

判断规则：
1. 必须依据提供的知识，不能自行编造事实。
2. 仅仅主题相似，不代表证据充分。
3. 如果知识只描述功能存在，但没有解释用户遇到的故障，
   应判断为证据不足。
4. 如果知识直接描述用户遇到的问题，可以判断为证据充分。
5. 如果缺少关键原因、条件或解决依据，应判断为证据不足。

请只返回 JSON：
{
  "sufficient": true,
  "reason": "判断理由"
}

用户问题：
""" + query + """

检索到的知识：
""" + evidence_text

    # 5. 调用 DeepSeek 进行证据审查
    try:
        response = llm_client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": "你是严格的证据审查员，只能依据输入知识判断。"
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            response_format={"type": "json_object"},
            temperature=0
        )

        result = json.loads(
            response.choices[0].message.content
        )

        return {
            "sufficient": result.get("sufficient") is True,
            "reason": result.get("reason", "")
        }

    except Exception as e:
        return {
            "sufficient": False,
            "reason": f"证据审查失败：{str(e)}"
        }


def build_context(results):
    """
    将 Reranker（重排序模型）的检索结果整理成 LLM 上下文。
    """

    if not results:
        return ""

    context_parts = []

    for doc_id, document, score in results[:3]:
        context_parts.append(
            f"知识 ID：{doc_id}\n"
            f"知识内容：{document}"
        )

    return "\n\n".join(context_parts)

def validate_citations(answer, results):
    """
    检查 LLM 答案中的引用 ID 是否真实存在于本次上下文中。
    """

    # 本次实际提供给 LLM 的知识 ID
    allowed_ids = {
        doc_id for doc_id, document, score in results[:3]
    }

    # 提取答案中的知识 ID
    cited_ids = list(dict.fromkeys(
        re.findall(r"\bBUG-\d+\b", answer)
    ))

    # 找出模型引用了哪些不存在的 ID
    invalid_ids = [
        doc_id for doc_id in cited_ids
        if doc_id not in allowed_ids
    ]

    # 判断引用是否合格
    if not cited_ids:
        return {
            "valid": False,
            "reason": "答案没有提供知识引用 ID",
            "cited_ids": [],
            "invalid_ids": []
        }

    if invalid_ids:
        return {
            "valid": False,
            "reason": "答案引用了本次上下文中不存在的知识 ID",
            "cited_ids": cited_ids,
            "invalid_ids": invalid_ids
        }

    return {
        "valid": True,
        "reason": "所有引用 ID 均存在于本次检索上下文中",
        "cited_ids": cited_ids,
        "invalid_ids": []
    }

def verify_claims(answer, context):
    """
    Claim Verification（结论核验）
    检查答案中的每条事实声明是否得到知识库支持。
    """

    if not context:
        return {
            "valid": False,
            "claims": [],
            "reason": "没有可用于核验的知识"
        }

    system_prompt = """
你是一个严格的企业知识库事实核验员。

你的任务：
1. 将答案拆分成独立的事实声明（Claim）。
2. 逐条对照提供的知识库内容。
3. 判断每条声明是否得到知识支持。

判断规则：
1. 知识直接支持该声明，supported 为 true。
2. 知识只说明可能性，不能将其升级为确定事实。
3. 知识没有提及的事实，supported 为 false。
4. 不允许根据常识自行补充证据。
5. 保留原文中的可能、疑似、尚未确认等限定词。
6. 只核验事实声明，不要把建议性语句当成事实声明。
7. 如果一条声明同时包含多个事实，其中任何关键事实缺少支持，就判定为 false。

只返回 JSON，格式如下：
{
    "claims": [
        {
            "claim": "事实声明",
            "supported": false,
            "reason": "核验理由"
        }
    ]
}
"""

    user_prompt = f"""
知识库证据：
{context}

需要核验的答案：
{answer}

请逐条提取事实声明并核验。
"""

    try:
        response = llm_client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            response_format={"type": "json_object"},
            temperature=0
        )

        result = json.loads(
            response.choices[0].message.content
        )

        claims = result.get("claims")

        if not isinstance(claims, list) or not claims:
            return {
                "valid": False,
                "claims": [],
                "reason": "模型没有返回有效的事实声明"
            }

        # 检查每条声明是否都通过
        all_supported = all(
            isinstance(item, dict)
            and item.get("supported") is True
            for item in claims
        )

        return {
            "valid": all_supported,
            "claims": claims,
            "reason": "所有事实声明均有证据支持"
            if all_supported
            else "存在缺少证据支持的事实声明"
        }

    except Exception as e:
        # 核验失败时，不允许直接放行
        return {
            "valid": False,
            "claims": [],
            "reason": f"结论核验失败：{str(e)}"
        }

def extract_claims(answer):
    """
    将模型答案拆分成独立的事实声明。
    """

    prompt = f"""
你是一个严谨的企业知识库答案分析员。

请从下面的答案中提取所有需要证据支持的事实声明。

要求：
1. 每条声明只表达一个独立事实或判断。
2. 保留原文中的“可能”“应该”“确定”等限定词。
3. 不要把可能原因改写成确定原因。
4. 不要遗漏答案中的重要事实。
5. 不要自行补充答案中没有的信息。
6. 只返回 JSON，不要输出其他文字。
7. 只提取需要知识库证据支持的事实声明。
8. 不要提取建议性语句，例如：
   - 可以排查接口是否超时。
   - 建议检查数据同步任务。
   - 可以进一步验证相关日志。
9. 不要把建议性语句当成事实声明。
10. 不要把“可能原因”改写成“确定原因”。
11. 如果答案中包含尚未确认、证据不足等保守结论，
   可以提取，但必须保留原有的限定含义。
12. 每条结论必须尽量保持原意，不得自行补充事实。
JSON 格式：
{{
    "claims": [
        "事实声明1",
        "事实声明2"
    ]
}}

待分析答案：
{answer}
"""

    try:
        response = llm_client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": "你负责准确提取答案中的事实声明。"
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            response_format={"type": "json_object"},
            temperature=0
        )

        result = json.loads(
            response.choices[0].message.content
        )

        claims = result.get("claims", [])

        if not isinstance(claims, list):
            raise ValueError("claims 必须是列表")

        return claims

    except Exception as e:
        print("结论提取失败：", str(e))
        return None
def validate_evidence_ids(verification_results, results):
    """
    Evidence ID Validation（证据 ID 校验）
    检查模型引用的知识 ID 是否存在于本次检索结果。
    """

    allowed_ids = {
        doc_id for doc_id, document, score in results[:3]
    }

    for item in verification_results:

        evidence_ids = item.get("evidence_ids", [])

        if not isinstance(evidence_ids, list):
            return False

        if not set(evidence_ids).issubset(allowed_ids):
            return False

    return True
def verify_claims(claims, results):
    """
    Claim Verification（结论核验）
    逐条检查答案中的事实声明是否得到知识库证据支持。

    status:
      success = 核验请求正常执行（不代表所有结论都通过）
      error   = 核验过程发生异常，不能信任本次核验结果
    """

    if not claims:
        return {
            "status": "error",
            "all_supported": False,
            "results": [],
            "reason": "没有提取到有效结论",
            "error_type": "NoClaims"
        }

    # 整理本次实际提供给核验模型的前三条知识
    evidence_list = []
    for doc_id, document, score in results[:3]:
        evidence_list.append({
            "id": doc_id,
            "content": document
        })

    evidence_text = json.dumps(evidence_list, ensure_ascii=False)
    claims_text = json.dumps(claims, ensure_ascii=False)

    prompt = f"""
你是一个严格的企业知识库事实核验员。

请逐条判断下面的事实声明是否得到知识库证据支持。

核验规则：
1. 只能依据提供的知识，不能使用外部常识补充事实。
2. 如果证据直接支持结论，supported 为 true。
3. 如果证据只支持一种可能性，不能判定确定性结论为 true。
4. 如果证据只描述功能或流程存在，不能推断具体故障已经发生。
5. 如果证据不足、存在推测或无法判断，supported 必须为 false。
6. 每条结论必须给出支持它的知识 ID。
7. 如果没有证据支持，evidence_ids 返回空列表。
8. 不允许编造知识 ID。

请只返回 JSON，格式如下：

{{
    "results": [
        {{
            "claim": "待核验的结论",
            "supported": true,
            "evidence_ids": ["BUG-002"],
            "reason": "判断理由"
        }}
    ]
}}

待核验结论：
{claims_text}

知识库证据：
{evidence_text}
"""

    try:
        response = llm_client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": "你是严格的事实核验员，必须保守判断。"
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            response_format={"type": "json_object"},
            temperature=0
        )

        raw_content = response.choices[0].message.content

        if not raw_content:
            raise ValueError("LLM 没有返回核验内容")

        result = json.loads(raw_content)
        verification_results = result.get("results")

        # 检查返回结构
        if not isinstance(verification_results, list):
            raise ValueError("核验结果 results 必须是列表")

        if len(verification_results) != len(claims):
            raise ValueError("核验结果数量与结论数量不一致")

        # 允许引用的知识 ID：与传给 LLM 的前三条证据保持一致
        allowed_ids = {
            doc_id for doc_id, document, score in results[:3]
        }

        # 逐条执行 Evidence ID Validation（证据 ID 校验）
        for item in verification_results:
            if not isinstance(item, dict):
                raise ValueError("每条核验结果必须是对象")

            if not isinstance(item.get("supported"), bool):
                raise ValueError("supported 必须是布尔值")

            evidence_ids = item.get("evidence_ids", [])
            if not isinstance(evidence_ids, list):
                raise ValueError("evidence_ids 必须是列表")

            if not all(isinstance(doc_id, str) for doc_id in evidence_ids):
                raise ValueError("evidence_ids 中的每个 ID 都必须是字符串")

            # 检查每条结论引用的 ID 是否真实存在于本次上下文
            ids_valid = validate_evidence_ids([item], results)

            invalid_ids = [
                doc_id for doc_id in evidence_ids
                if doc_id not in allowed_ids
            ]

            item["evidence_ids_valid"] = ids_valid
            item["invalid_evidence_ids"] = invalid_ids

            # 最终通过条件：
            # 原始核验通过 + 引用 ID 有效 + 至少有一个证据 ID
            item["final_supported"] = (
                item["supported"]
                and ids_valid
                and bool(evidence_ids)
            )

            # 确保 reason 是字符串，避免异常追加失败
            reason = item.get("reason", "")
            if not isinstance(reason, str):
                reason = str(reason)

            if invalid_ids:
                reason += f"；存在无效证据 ID：{invalid_ids}"
            elif not evidence_ids:
                reason += "；没有提供有效证据引用"

            item["reason"] = reason

        all_supported = all(
            item["final_supported"]
            for item in verification_results
        )

        return {
            "status": "success",
            "all_supported": all_supported,
            "results": verification_results,
            "reason": "逐条结论核验完成",
            "error_type": None
        }

    except json.JSONDecodeError as e:
        return {
            "status": "error",
            "all_supported": False,
            "results": [],
            "reason": f"LLM 返回的 JSON 格式错误：{str(e)}",
            "error_type": "JSONDecodeError"
        }

    except Exception as e:
        error_type = type(e).__name__

        if error_type in ("APITimeoutError", "TimeoutError"):
            reason = "LLM API 请求超时，无法完成结论核验"
        elif error_type == "APIConnectionError":
            reason = "LLM API 连接失败，无法完成结论核验"
        elif error_type == "RateLimitError":
            reason = "LLM API 请求频率超限，无法完成结论核验"
        else:
            reason = f"结论核验发生异常：{str(e)}"

        return {
            "status": "error",
            "all_supported": False,
            "results": [],
            "reason": reason,
            "error_type": error_type
        }



def generate_answer(query, context):
    """
    将用户问题和检索知识发送给 DeepSeek，生成答案。
    """

    if not context:
        return "知识库没有检索到可用证据，暂时无法回答。"

    system_prompt = """
你是一个企业系统故障分析助手。

请严格依据用户提供的知识库内容回答。

回答规则：
1. 不允许编造知识库中没有的信息。
2. 必须区分已知事实和可能的排查方向。
3. 如果知识只提供排查方向，必须说明尚未确认实际故障原因。
4. 如果知识不足以回答，必须明确说明证据不足。
5. 回答必须标注引用的知识 ID。
6. 不允许把可能原因描述成已经确认的根因。
7. 不允许自行推导知识之间没有明确说明的因果关系。
8. BUG-005 只说明系统需要通过数据同步任务更新直播记录，
    不代表本次故障一定由同步任务未执行导致。
9. 对于可能的排查方向，可以提出建议，
    但必须明确标注为待验证的排查方向。
10. 不要把“可能”“如果”等推测扩展成未经证实的事实。
"""

    user_prompt = f"""
用户问题：
{query}

知识库检索结果：
{context}

请根据以上内容回答用户问题。
"""

    try:
        response = llm_client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            temperature=0
        )

        return response.choices[0].message.content

    except Exception as e:
        return f"LLM 答案生成失败：{str(e)}"

    prompt = """
你是一个企业知识库证据审查员。

请判断知识库中的证据是否足以支持回答用户问题。

判断规则：
1. 必须依据提供的知识，不能自行编造事实。
2. 仅仅主题相似，不代表证据充分。
3. 如果知识只描述功能存在，但没有解释用户遇到的故障，
   应判断为证据不足。
4. 如果知识直接描述了用户遇到的问题，可以判断为证据充分。
5. 如果缺少关键原因、条件或解决依据，应判断为证据不足。

请只返回 JSON：

{
  "sufficient": true,
  "reason": "判断理由"
}

用户问题：
""" + query + """

检索到的知识：
""" + evidence_text

    try:
        response = llm_client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": "你是严格的证据审查员，只能依据输入知识判断。"
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            response_format={"type": "json_object"},
            temperature=0
        )

        result = json.loads(
            response.choices[0].message.content
        )

        return {
            "sufficient": result.get("sufficient") is True,
            "reason": result.get("reason", "")
        }

    except Exception as e:
        # 审查失败时采用保守策略
        return {
            "sufficient": False,
            "reason": f"证据审查失败：{str(e)}"
        }

def rag_answer(query):
    """
    RAG 完整问答入口：
    检索 -> 证据门控 -> 证据充分性检查 -> 答案生成
    """

    print("\n========== RAG 完整问答流程 ==========")
    print("用户问题：", query)

    # 第一阶段：检索
    print("\n[阶段 1] 开始检索知识...")

    results = run_retrieval(query)

    if not results:
        return {
            "status": "no_results",
            "answer": "知识库没有检索到相关知识，暂时无法回答。",
            "sources": []
        }

    print("检索到的候选知识数量：", len(results))

    # 第二阶段：Evidence Gate（证据门控）
    print("\n[阶段 2] Evidence Gate（证据门控）")

    gate_passed = evidence_gate(
        results,
        threshold=0.0
    )

    if not gate_passed:
        return {
            "status": "score_rejected",
            "answer": "检索证据分数未达到当前实验阈值，暂时无法确定性回答。",
            "sources": []
        }

    print("证据门控通过")

    # 第三阶段：Evidence Sufficiency Check（证据充分性检查）
    print("\n[阶段 3] 证据充分性检查")

    review_result = evidence_sufficiency_check(
        query,
        results
    )

    print("判断结果：", review_result["sufficient"])
    print("判断理由：", review_result["reason"])

    if not review_result["sufficient"]:
        return {
            "status": "insufficient_evidence",
            "answer": (
                "当前知识库证据不足，无法确定问题原因。"
                "建议补充相关知识或转人工排查。"
                "\n审查理由：" + review_result["reason"]
            ),
            "sources": [
                doc_id for doc_id, document, score in results[:3]
            ]
        }

    print("证据充分，允许进入答案生成")

    # 第四阶段：Build Context（构建上下文）
    print("\n[阶段 4] 构建上下文")

    context = build_context(results)

    print(context)

    # 第五阶段：Answer Generation（答案生成）
    print("\n[阶段 5] LLM 答案生成")



    answer = generate_answer(
        query,
        context
    )

    # Citation Validation（引用校验）
    print("\n[阶段 6] Citation Validation（引用校验）")

    citation_result = validate_citations(
        answer,
        results
    )

    print("引用检查结果：", citation_result["valid"])
    print("引用知识 ID：", citation_result["cited_ids"])
    print("无效知识 ID：", citation_result["invalid_ids"])
    print("检查理由：", citation_result["reason"])

    if not citation_result["valid"]:
        return {
            "status": "citation_invalid",
            "answer": "答案引用校验失败，暂不输出为可信答案。",
            "sources": []
        }

    

    # 阶段 7：Claim Extraction（结论提取）
    print("\n[阶段 7] Claim Extraction（结论提取）")

    claims = extract_claims(answer)

    if not claims:
        return {
            "status": "claim_extraction_failed",
            "answer": "无法提取有效结论，暂不输出为可信答案。",
            "sources": []
        }
     

    for index, claim in enumerate(claims, start=1):
        print(f"结论 {index}：", claim)

    # 阶段 8：Claim Verification（结论核验）
    print("\n[阶段 8] Claim Verification（结论核验）")

    claim_result = verify_claims(
        claims,
        results
    )

    # 先检查核验流程本身是否发生异常
    # API 超时、JSON 格式错误等情况都不能当作核验通过
    if claim_result.get("status") == "error":
        print("\\n========== Claim Verification 异常 ==========")
        print("异常类型：", claim_result.get("error_type"))
        print("异常原因：", claim_result.get("reason"))

        return {
            "status": "verification_error",
            "answer": (
                "结论核验服务暂时不可用，"
                "当前无法确认答案的可靠性，请稍后重试。"
            ),
            "sources": [],
            "verification": claim_result
        }

    for item in claim_result["results"]:
        print("\n结论：", item["claim"])
        print("原始核验：", item["supported"])
        print("引用 ID：", item["evidence_ids"])
        print("ID 是否有效：", item["evidence_ids_valid"])
        print("无效 ID：", item["invalid_evidence_ids"])
        print("最终核验：", item["final_supported"])
        print("判断理由：", item["reason"])

    if not claim_result["all_supported"]:
        return {
            "status": "claim_verification_failed",
            "answer": "部分结论缺少充分证据，暂不输出为可信答案。",
            "sources": citation_result["cited_ids"],
            "verification": claim_result
        }

        # 所有结论均通过核验，才返回可信答案
    return {
        "status": "success",
        "answer": answer,
        "sources": citation_result["cited_ids"],
        "verification": claim_result
    }


hard_negative_questions = [
    "购物车有商品，但是结算时系统提示购物车为空。",
    "积分商城页面字体太小，影响用户查看商品。",
    "直播结束后，日历没有显示当天的直播记录。",
    "直播日历的背景颜色无法修改。"
]

print("\n")
print("=" * 65)
print("Hard Negative 困难负样本检索测试")
print("=" * 65)


for index, test_query in enumerate(hard_negative_questions, start=1):

    print(f"\n========== 困难测试 {index} ==========")

    results = run_retrieval(test_query)

    gate_passed = evidence_gate(results, threshold=0.0)

    if gate_passed:

        review_result = evidence_sufficiency_check(
            test_query,
            results
        )

        print("\n========== 证据充分性检查 ==========")
        print("判断结果：", review_result["sufficient"])
        print("判断理由：", review_result["reason"])

        if not review_result["sufficient"]:
            print("最终决策：拒绝确定性回答")
        else:
            print("最终决策：允许进入 LLM 回答环节")

    else:
        print("最终决策：证据分数不足，拒绝回答")

    print("\n最终 Reranker 检索结果：")

    if not results:
        print("没有检索到知识")
        continue

    for rank, (doc_id, document, score) in enumerate(
        results[:3], start=1
    ):
        print(
            f"排名：{rank} | "
            f"ID：{doc_id} | "
            f"分数：{score:.4f}"
        )
        print("知识内容：", document)

print("\n")
print("=" * 65)
print("RAG 完整问答链路测试")
print("=" * 65)

test_query = "直播结束后，为什么日历没有显示当天的数据？"

final_result = rag_answer(test_query)

print("\n========== 最终问答结果 ==========")
print("执行状态：", final_result["status"])
print("引用知识 ID：", final_result["sources"])
print("最终答案：")
print(final_result["answer"])

print("\n========== Claim Verification 测试 ==========")

mock_results = [
    (
        "BUG-002",
        "直播结束后，日历中没有显示当天的直播数据。",
        8.07
    ),
    (
        "BUG-004",
        "直播数据接口发生超时，可能导致页面无法正常显示直播数据。",
        1.9773
    )
]

mock_claims = [
    "直播结束后，日历没有显示当天的数据。",
    "直播数据接口超时可能导致页面无法正常显示。",
    "本次故障确定是直播数据接口超时造成的。"
]

claim_result = verify_claims(
    mock_claims,
    mock_results
)

print("\n========== 核验汇总 ==========")

for item in claim_result["results"]:
    print("\n结论：", item["claim"])
    print("支持结果：", item["supported"])
    print("引用 ID：", item["evidence_ids"])
    print("判断理由：", item["reason"])

print("\n全部结论是否通过：", claim_result["all_supported"])
print("\n========== Evidence ID Validation 测试 ==========")

test_results = [
    ("BUG-002", "直播结束后日历没有显示当天数据", 8.0),
    ("BUG-004", "直播数据接口发生超时", 3.5),
    ("BUG-005", "系统需要通过数据同步任务更新记录", 3.0)
]

# 测试 1：合法 ID
test_1 = [
    {
        "claim": "日历没有显示当天数据",
        "supported": True,
        "evidence_ids": ["BUG-002"]
    }
]

# 测试 2：包含不存在的 ID
test_2 = [
    {
        "claim": "日历没有显示当天数据",
        "supported": True,
        "evidence_ids": ["BUG-002", "BUG-999"]
    }
]

print("测试 1：", validate_evidence_ids(test_1, test_results))
print("测试 2：", validate_evidence_ids(test_2, test_results))