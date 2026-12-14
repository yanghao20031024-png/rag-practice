# RAG 可信问答：从检索到「不知道该不该答」

一个面向企业故障知识库的 RAG 系统。目标不是「能答」，而是**答得出来、答得对、答不出来时说得清**。

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![BGE](https://img.shields.io/badge/BGE-Embedding%20%2B%20Reranker-1F6FEB)
![DeepSeek](https://img.shields.io/badge/LLM-DeepSeek-4B6BFB)
![Recall](https://img.shields.io/badge/Recall%402-73.3%25-brightgreen)
![Faithfulness](https://img.shields.io/badge/Faithfulness-100%25%2046%2F46-brightgreen)

本服务已作为独立检索服务，被 [enterprise-agent](https://github.com/yanghao20031024-png/enterprise-agent) 的 `query_knowledge` 工具调用，形成「诊断 → 查知识 → 出结论」闭环。

---

## 一条命令看效果

```bash
python demo.py
```

```
用户问题：点击提交订单没有反应，订单没生成
系统回答：
  结论：…最接近的是"订单提交失败"故障…知识片段只说明这些是"可能原因"，
        不能确定具体是哪一项 [1]。
  处理步骤：1. 检查订单请求记录 [1] …
  说明：知识片段未覆盖"点击无反应"这一具体现象的直接原因。

用户问题：用户积分丢失
系统回答：无法回答
  原因：知识片段只涉及积分不足、购物车为空和订单提交失败，
        未描述或处理用户积分丢失的问题。

用户问题：今天中午吃什么
系统回答：无法回答
  原因：检索分数不足，直接拒绝（未调用大模型）
```

三个问题，三种行为：**回答 / 擦边拒答 / 无关拒答**。后两个都没花生成的钱。

---

## 链路

```
问题
 ├─ ① 切块     按小节切，标题拼进正文
 ├─ ② 向量化   BGE，512 维
 ├─ ③ 检索     向量 + BM25 双路召回，RRF 融合
 ├─ ④ 精排     BGE-Reranker 交叉编码
 ├─ ⑤ 门控     分数闸（免费）+ LLM 证据审查（只对擦边区）
 └─ ⑥ 生成     带编号引用的答案
```

---

## 四个关键决策（都有数据支撑）

### 1. 为什么检索之后要再排一次序

同一批问题，两把尺子的差距：

| | 相关 | 同领域噪声 | 区分度 |
|---|---|---|---|
| 嵌入相似度 | 0.846 | 0.493 | 0.35 |
| Reranker | 5.240 | −10.197 | **15.4（44 倍）** |

嵌入模型说"都有点像"，Reranker 说"这个能答、那个不能"。**相似 ≠ 可回答。**

### 2. 为什么切法要按结构，不按字数

| 切法 | 块数 | Recall@1 | Recall@2 | 可答率 |
|---|---|---|---|---|
| 按字数切 | 5 | 100% | 100% | 86.7% |
| 按标题切 | 5 | 100% | 100% | 100% |
| 按小节切 | 20 | 33.3% | 73.3% | 100% |

粗块 100% 是假象——一块包含整条故障，怎么问都能"命中"，但 80% 是无关内容。细块干净，但 R@1 掉到 33%。

**真正的取舍是「精度 vs 召回」**，这也是下一步做 small-to-big 的动机。

### 3. 为什么单阈值不够，必须两级门控

22 条正负样本的分数分布：

```
正样本最低分  2.862
负样本最高分  2.970   ← 重叠，且方向是反的
```

阈值取 2.5：0 漏答 / 1 误答；取 3.0：3 漏答 / 0 误答。

**不存在完美阈值。** 所以设计成两级：

- 分数闸（免费）：阈值 2.5，宁可放进来
- LLM 审查（收费）：只对 2.5 ~ 4.0 的擦边区调用

结果：**误答 0、漏答 0，LLM 调用从 16 次降到 5 次**。

### 4. 为什么答案要带 `cited_ids`

模型的引用可能是编的。返回值里带 `cited_ids`，下游才能校验"引用的编号是否真实存在"。

**模型输出的东西，必须能被程序验证。**

---

## 评估体系

一条命令：

```bash
python run_eval.py
```

对比基线并报警：

```
配置：分数闸 THRESHOLD = 2.5，问题数 = 22

by_heading       5    100.0%     100.0%     100.0%     85.7%

⚠ 发现退步：
   - by_heading / answerable_rate: 100.0% → 80.0% (-20.0%)
✓ 发现改善：
   + by_heading / reject_rate: 85.7% → 100.0% (+14.3%)
```

两层评估：

| 评什么 | 指标 | 结果 |
|---|---|---|
| 检索 | Recall@1 / Recall@2 / 可答率 | 见上表 |
| 生成 | Faithfulness（声明有依据比例） | **100%（46/46）** |

**忠实度评估器经过对照实验验证**：喂入 3 条故意编造的答案（编造原因 / 把"可能"说成"确定" / 编造操作步骤），全部被判 0%。

> 评估器抓不住坏答案，它给好答案打的高分就毫无意义。

---

## 目录结构

```
rag/           核心包
  chunking.py    三种切法（字数 / 标题 / 小节）
  embedding.py   BGE 向量化，延迟加载
  retrieval.py   向量检索 + BM25 + RRF
  rerank.py      Reranker 精排
  gate.py        分数闸（阈值唯一来源）
  sufficiency.py 第二道闸：LLM 证据审查
  generate.py    生成带引用的答案
  faithfulness.py 忠实度评估
  dataset.py     评估集加载
  pipeline.py    链路编排

corpus/
  manual.md      知识库（5 条真实业务故障）
  questions.md   评估集（15 正 + 7 负）

experiments/   过程实验脚本（切法对比、阈值标定、门控验证…）
legacy/        最初的学习用 demo 脚本
demo.py        端到端演示
run_eval.py    一条命令跑评估 + 回归对比
```

---

## 快速开始

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

cp .env.example .env            # 填入 DEEPSEEK_API_KEY
```

Windows 下用 `py.cmd` 可以跳过环境变量设置：

```bash
.\py demo.py
.\py run_eval.py
```

---

## 作为服务运行（供 Agent 调用）

`service.py` 把检索能力暴露成 HTTP 接口，供 `enterprise-agent` 调用。

```bash
.venv\Scripts\python.exe -m uvicorn service:app --port 8001
```

| 接口 | 说明 |
|---|---|
| `GET /health` | 健康检查，返回知识库块数 |
| `POST /search` | 检索，返回带分数的候选条目 |
| `POST /documents` | 上传 `.md` / `.txt` 文档并增量加入索引（需鉴权） |

```bash
curl -X POST http://127.0.0.1:8001/search \
  -H "Content-Type: application/json" \
  -d '{"query": "上传图片格式不支持", "top_k": 2}'
```

### 上传文档到知识库

`POST /documents` 接收 multipart 文件，只支持 UTF-8 编码的 `.md` / `.txt`，
单文件上限 2MB。原文保存到 `corpus/uploads/`，随后复用现有标题切分逻辑切块、
计算 embedding 并增量加入内存索引；上传成功后无需重启，`/search` 立即可检索到。
服务在本地重启时也会重新加载 `corpus/uploads/` 下已有文档。

上传是写知识库的操作，必须鉴权，防止任何人往知识库里塞假资料（知识库投毒）：
先配置环境变量 `RAG_API_KEY`，请求时在 `X-API-Key` 请求头带上同一个值。
**未配置 `RAG_API_KEY` 时上传接口直接禁用（fail closed）**，不会放行匿名上传。

```bash
export RAG_API_KEY='replace-with-a-long-random-secret'

curl -X POST http://127.0.0.1:8001/documents \
  -H "X-API-Key: $RAG_API_KEY" \
  -F "file=@new-fault.md"
```

成功返回保存后的文件名、切分块数和新增 `doc_id` 列表，例如：

```json
{
  "filename": "new-fault-20261214120000123456-abcdef12.md",
  "chunk_count": 2,
  "doc_ids": ["UPLOAD-new-fault-20261214120000123456-abcdef12-md#0", "UPLOAD-new-fault-20261214120000123456-abcdef12-md#1"]
}
```

> **持久化限制**：Railway 等平台的文件系统通常是临时的，重新部署后
> `corpus/uploads/` 里的上传文件会丢失。当前实现适合本地和单机验证；
> 生产环境应把原文存到对象存储，并把向量存入向量数据库或持久化卷。

**启动要等 20–30 秒**：lifespan 会加载 Embedding 和 Reranker 两个模型。
为什么要预热整条链路：只建索引不够，`retrieve()` 内部还会用到 Reranker，
它第一次调用时才加载，不预热的话第一个请求会撞上调用方的工具超时。

> **注意**：`service.py` 只做检索，不做分数门控与生成。门控在 `rag/pipeline.py`，生成在 `rag/generate.py`，供本地 `demo.py` 与评估使用。
>
> 默认只监听 `127.0.0.1`，**仅本机可访问**。
> 要让别的机器调用，需要绑定 `0.0.0.0` 并开放端口，或部署到服务器。

### 部署

已部署到 Railway（分支 `deploy/rag-service`），供 Agent 线上调用。`/health` 与 `/search` 暂未加鉴权，域名不公开分享；`POST /documents` 必须配置 `RAG_API_KEY` 并通过 `X-API-Key` 鉴权。

---

## 作为 MCP server 运行（供支持 MCP 的 Agent 调用）

`mcp_server.py` 把同一份检索能力包成 [MCP](https://modelcontextprotocol.io) server。
MCP 是 Agent 和工具之间的统一协议：任何支持 MCP 的 Agent（Claude Code、Cursor、
自研 Agent 等）配上 server 地址就能直接查这个知识库，不用照着私有 HTTP 接口写对接代码。

启动（streamable HTTP 传输）：

```bash
.venv\Scripts\python.exe mcp_server.py
# 默认监听 0.0.0.0:8080，端口可用环境变量 PORT 覆盖
# MCP endpoint: http://<host>:<port>/mcp
```

暴露的 tool：

| tool | 参数 | 说明 |
|---|---|---|
| `query_knowledge` | `question`（必填）、`top_k`（默认 2，范围 1~5） | 检索故障知识库，返回带分数的候选条目（`doc_id` / `title` / `text` / `score`） |

别的 Agent 连接示例（以支持 MCP 的客户端配置为例，地址换成实际部署地址）：

```json
{
  "mcpServers": {
    "rag-knowledge": {
      "url": "http://127.0.0.1:8080/mcp"
    }
  }
}
```

与 `service.py` 的关系：两者是同一份检索能力的两个入口，内部都走
`rag.pipeline.retrieve`、共用同一份索引；都只做检索，不做分数门控与生成，
分数判断留给调用方。启动同样要等模型预热（Embedding + Reranker）。

> **注意**：暂未加鉴权，不要把 server 地址公开分享，只给自己的 Agent 用。

---

## 已知限制

1. **语料很小**：5 条故障、约 2.7k 字。指标只能说明链路有效，不代表真实规模下的表现。
2. **评估集多为自造**：15 条正样本按文档逻辑编写，只有 4 条负样本来自真实问题。真实问法会让指标下降。
3. **第三周的关键结论基于 22 条样本**：阈值重叠区间（2.862~2.970）是这个规模下的观测值，扩样后会变。
4. **pytest 刚起步**：空结果守卫（无结果时不调 LLM，直接返回固定回复）与 2 项测试在分支 `fix/rag-empty-guard`，待合入 master；master 目前仍为脚本式评估。

---

## Roadmap

- [x] 作为工具接入 Agent，形成「诊断 → 查知识 → 出结论」闭环
- [ ] Small-to-big retrieval：小节检索、返回父块，同时拿到精度与上下文
- [ ] 扩充真实语料与真实问法
- [ ] pytest 化，接入 CI

---

## License

MIT
