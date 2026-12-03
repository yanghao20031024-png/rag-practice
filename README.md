# RAG 学习与实践：从向量检索到可信回答

不是 RAG 框架的复刻，而是**把一条 RAG 链路拆成 20 个可独立运行的实验**，逐个验证每个环节到底在解决什么问题、什么时候会失效。

目标很具体：让系统在**证据不足的时候闭嘴**，而不是编一段听起来很专业的答案。

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5-FF6B35)
![BGE](https://img.shields.io/badge/BGE-Embedding%20%2B%20Reranker-1F6FEB)
![DeepSeek](https://img.shields.io/badge/LLM-DeepSeek-4B6BFB)

---

## 链路总览

```text
                        ┌──────────── 查询侧 ────────────┐
用户问题 ──→ 查询分解 ──→ LLM 元数据路由 ──→ 模块过滤条件
                        └────────────────────────────────┘
                                    │
              ┌─────────────────────┴─────────────────────┐
              │                                           │
        向量检索（BGE）                            BM25 关键词检索
        ChromaDB / cosine                          jieba 分词
              │                                           │
              └────────────── RRF 融合 ────────────────────┘
                                    │
                            BGE-Reranker 精排
                                    │
                             证据门控（分数阈值）
                                    │
                        证据充分性判断（LLM 审查 + 后端校验）
                                    │
                           拒答  ←──┴──→  生成答案
                                              │
                                    引用校验 → 结论核验
                                              │
                                    评估 / 回归基线
```

---

## 为什么这么设计

| 环节 | 解决什么问题 | 不做会怎样 |
|---|---|---|
| **混合检索（向量 + BM25）** | 向量检索对专有名词、错误码、编号不敏感 | "BUG-004" 这种词会被语义模型当成噪声 |
| **RRF 融合** | 两路检索分数尺度不同，不能直接加权 | 一方分数天然更大，融合等于退化成单路 |
| **Reranker 精排** | 召回阶段看的是"大致相关"，排序要的是"精确相关" | 正确文档排在召回池第 8 位，被 top-5 截掉 |
| **元数据路由** | 一个业务库混着多个模块，跨模块召回会引入干扰 | 问积分商城，返回直播模块的相似句 |
| **查询分解** | 用户一句话里常有多个独立意图 | 主意图主导召回，第二意图永远检索不到 |
| **证据门控** | 检索总是有 top-1，但 top-1 不等于"有答案" | 拿最不相关的一条硬答 |
| **证据充分性判断** | 分数高 ≠ 证据够，主题相似不等于能回答 | 把"功能存在"当成"故障原因" |
| **引用校验** | 模型会编造不存在的知识 ID | 答案里出现知识库里没有的来源 |
| **结论核验** | 模型会把"可能原因"写成"已确认根因" | 输出看起来确定、实际无依据的结论 |

---

## 脚本地图

### 第一阶段 · 基础链路

| 脚本 | 内容 |
|---|---|
| `chunking_demo.py` | `RecursiveCharacterTextSplitter` 中文切分，300 字 / 100 重叠，观察 chunk 长度分布 |
| `embedding_demo.py` | 文本 → 向量，理解维度与归一化 |
| `similarity_demo.py` | 余弦相似度计算，验证"语义相近 = 向量相近" |
| `vector_db_demo.py` | ChromaDB 增删查改基础操作 |
| `bge_chroma_demo.py` | BGE Embedding + ChromaDB 持久化，最小可用检索 |

### 第二阶段 · 检索优化

| 脚本 | 内容 |
|---|---|
| `reranker_demo.py` | BGE-Reranker 单独使用，观察精排前后的顺序变化 |
| `rag_rerank_demo.py` | 把 Reranker 接进 RAG 链路 |
| `hybrid_search_demo.py` | 向量 + BM25 双路召回，RRF 倒数排名融合 |
| `rag_comparison_demo.py` | 纯向量 / 混合检索 / 加 Reranker 三组对照 |
| `metadata_filter_demo.py` | ChromaDB `where` 条件过滤 |

### 第三阶段 · 查询理解与证据控制

| 脚本 | 内容 |
|---|---|
| `llm_routing_demo.py` | 用 LLM 判断问题属于哪个业务模块，生成过滤条件 |
| `llm_query_routing_demo.py` | 路由 + 查询的组合链路 |
| `routing_evaluation_demo.py` | 路由准确率评估 |
| `hybrid_rerank_demo.py` | **完整链路**：查询分解 → LLM 路由 → 混合检索 → RRF → Reranker → 证据门控 → 充分性判断 → 生成 → 引用校验 → 结论核验 |

### 第四阶段 · 评估与回归

| 脚本 | 内容 |
|---|---|
| `rag_evaluation_demo.py` | 检索指标：Recall@K / Precision@K / MRR / NDCG |
| `faithfulness_demo.py` | 忠实度评估器：拆解答案的事实声明，逐条核对是否有证据支持 |
| `answer_relevancy_demo.py` | 答案相关性评估器：只判"是否回答了问题"，不判事实对错 |
| `combined_evaluation_demo.py` | 两个评估器联合判定，任一不通过即整体不通过 |
| `evaluation_dataset_demo.py` | 批量评估 + MAE（评估器 vs 人工打分）+ Precision/Recall/F1 + 回归基线对比 |
| `evaluation_dataset.json` | 10 类典型失败模式样本（过度推断、遗漏核心、曲解引用、编造修复方案…） |
| `regression_baseline.json` | 回归基线：通过状态、指标分数、无依据结论数量 |

---

## 快速开始

```bash
git clone https://github.com/yanghao20031024-png/rag-practice.git
cd rag-practice

python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
```

首次运行会自动下载 BGE 模型（约 100MB + 1.1GB）：

- `BAAI/bge-small-zh-v1.5` — Embedding
- `BAAI/bge-reranker-base` — Reranker

配置 API Key：

```bash
# .env
DEEPSEEK_API_KEY=sk-xxxxxxxx
```

运行：

```bash
# 不需要 API Key
python chunking_demo.py
python bge_chroma_demo.py
python hybrid_search_demo.py

# 需要 API Key
python hybrid_rerank_demo.py
python evaluation_dataset_demo.py
```

---

## 关键指标

`evaluation_dataset_demo.py` 会输出三类数字：

| 指标 | 含义 |
|---|---|
| **MAE** | 评估器打分与人工打分的平均绝对误差 —— 衡量"裁判准不准" |
| **Precision / Recall / F1** | 评估器判定"通过/不通过"与人工判定的一致性 |
| **Regression** | 新版本相对基线的改善 / 退化 / 稳定通过 / 未解决 |

`rag_evaluation_demo.py` 输出检索侧指标：`Recall@K`、`Precision@K`、`MRR@K`、`NDCG@K`。

---

## 已知限制

这是个**学习型项目**，以下几点是明确的边界，写在前面避免误导：

1. **语料规模小**：检索示例使用 6 条业务短句，`top_k` 几乎覆盖全部语料，检索指标接近满分，只能验证链路连通性，**不代表真实检索效果**。
2. **评估集答案手写**：`evaluation_dataset.json` 里的 `answer` 是人工构造的失败样本，用于校准评估器；尚未接入真实管线产出的答案。
3. **证据门控阈值未标定**：`evidence_gate` 的阈值目前为实验值，需要用正负样本分布重新标定。
4. **脚本尚未包化**：各 demo 独立运行，数据与配置存在重复。

以上四条都在 Roadmap 里。

---

## Roadmap

- [ ] 把 `hybrid_rerank_demo.py` 抽成 `rag_pipeline` 包：`retrieve()` / `generate()` / `answer()` 三个入口
- [ ] 换真实语料：PDF / Word 手册解析，按标题层级切块，保留 `source / page / section` 元数据
- [ ] 评估集接入真实管线，把"评估裁判"扩展成"评估系统"
- [ ] 用正负样本分布标定证据门控阈值
- [ ] 作为工具接入 LangGraph Agent，实现"证据不足自动重新检索"

---

## License

MIT
