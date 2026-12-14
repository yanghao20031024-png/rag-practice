"""把 RAG 检索暴露成 MCP server。

为什么再包一层 MCP：
service.py 的 /search 是私有 HTTP 接口，别的 Agent 想查这个知识库，
得照着接口格式自己写对接代码。MCP 是 Agent 和工具之间的统一协议：
这里把检索能力包成 MCP server、暴露 query_knowledge 一个 tool，
任何支持 MCP 的 Agent（Claude Code、Cursor、自研 Agent 等）
配上 server 地址就能直接调用，不用看本仓库代码、不用写私有对接。

和 service.py 的关系：
- 两者是同一份检索能力的两个入口，内部都走 rag.pipeline.retrieve，
  索引也共用 service.get_index()，保证查到的是同一份知识库。
- service.py 供 enterprise-agent 现有的 HTTP 调用，行为不变；
  本文件供支持 MCP 的 Agent 调用。只做检索，不做门控与生成，
  与 /search 一致——分数判断留给调用方。

启动（streamable HTTP，远程部署用）：
    .venv\\Scripts\\python.exe mcp_server.py
    # 默认监听 0.0.0.0:8080，端口可用环境变量 PORT 覆盖
    # MCP endpoint: http://<host>:<port>/mcp

注意：暂未加鉴权，不要把地址公开分享；部署时只给自己的 Agent 用。
"""

import os

from mcp.server.fastmcp import FastMCP

from rag.pipeline import retrieve
from service import get_index

# 端口读环境变量 PORT（Railway 等平台注入），默认 8080，
# 与现有部署约定一致。host 绑 0.0.0.0，远程 Agent 才能连进来。
mcp = FastMCP(
    "rag-knowledge",
    host="0.0.0.0",
    port=int(os.environ.get("PORT", "8080")),
)


@mcp.tool()
def query_knowledge(question: str, top_k: int = 2) -> dict:
    """查询企业故障知识库，返回与问题最相关的历史故障条目。

    question: 要查询的问题，如「系统同步失败怎么办」
    top_k:    返回条数，默认 2，范围 1~5（与 service.py /search 一致）

    返回 {"results": [{"doc_id", "title", "text", "score"}, ...]}，
    按 Reranker 分数从高到低排序。只做检索、不做门控：
    分数低说明知识库里没有相关内容，调用方应据此判断是否采信，
    不要把低分结果当作事实依据。
    """
    question = question.strip()
    if not question:
        raise ValueError("question 不能为空")
    if len(question) > 2000:
        raise ValueError("question 过长（上限 2000 字）")

    top_k = max(1, min(top_k, 5))

    results = retrieve(question, get_index(), candidate_count=top_k)

    return {
        "results": [
            {
                "doc_id": item["doc_id"],
                "title": item["text"].splitlines()[0].strip(),
                "text": item["text"],
                "score": item["score"],
            }
            for item in results
        ]
    }


def _warm_up() -> None:
    """启动时把整条链路跑一遍，与 service.py 的 lifespan 同理。

    只建索引不够：retrieve() 内部还会用 Reranker，它第一次调用时
    才加载。不预热的话，第一个真实请求要等十几秒加载模型，
    容易撞上调用方 Agent 的工具超时。
    """
    retrieve("预热请求", get_index(), candidate_count=1)


if __name__ == "__main__":
    _warm_up()
    mcp.run(transport="streamable-http")
