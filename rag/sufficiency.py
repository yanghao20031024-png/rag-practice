"""第二道闸：用 LLM 判断检索到的证据能不能回答用户问题。

为什么需要这一层：
Reranker 的分数只能说明"这段文字和问题像不像"，不能说明"能不能回答"。
实测中"用户积分丢失"和"积分不足"语义高度接近，Reranker 给了 2.970，
比某些正样本（2.862）还高，所以单靠阈值必然误答或漏答。

分工：
- 第一道（分数）：便宜、快，用来粗筛，宁可放进来
- 第二道（本模块）：贵、准，用来最终裁定
"""

import json
import os

MODEL = "deepseek-chat"
MAX_EVIDENCE = 3

_client = None


def _get_client():
    """第一次调用时才读 .env、建客户端。"""
    global _client
    if _client is None:
        from dotenv import load_dotenv
        from openai import OpenAI

        load_dotenv()
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("没有读取到 DEEPSEEK_API_KEY，请检查 .env")

        _client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    return _client


SYSTEM_PROMPT = """你是严格的证据审查员，判断给定的知识片段能否回答用户的问题。

判断规则：
1. 主题相似不等于能回答。片段只提到相关功能或相关概念，但没有解释用户遇到的具体情况时，判为不能回答。
2. 片段直接描述了用户遇到的问题，或给出了针对该问题的处理方式，判为能回答。
3. 如果片段描述的是另一种问题（例如用户说"积分丢失"，片段只讲"积分不足"），判为不能回答。
4. 拿不准时，一律判为不能回答。

只返回 JSON：
{"can_answer": true 或 false, "reason": "一句话理由"}
不要输出 JSON 以外的内容。"""


def can_answer(query: str, results: list[dict]) -> dict:
    """判断证据是否足以回答。

    results: [{"doc_id": str, "text": str, "score": float}, ...]
    返回：{"can_answer": bool, "reason": str}
    """
    if not results:
        return {"can_answer": False, "reason": "没有检索到任何证据"}

    evidence_text = "\n\n".join(
        f"[{item['doc_id']}]\n{item['text']}" for item in results[:MAX_EVIDENCE]
    )

    user_prompt = f"""用户问题：
{query}

检索到的知识片段：
{evidence_text}
"""

    try:
        response = _get_client().chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0,
        )

        content = response.choices[0].message.content
        if not content:
            raise ValueError("模型返回空内容")

        data = json.loads(content)

        return {
            "can_answer": data.get("can_answer") is True,
            "reason": str(data.get("reason", "")),
        }

    except Exception as exc:
        # 审查失败时保守处理：不放行
        return {
            "can_answer": False,
            "reason": f"证据审查失败，保守拒绝：{type(exc).__name__}: {exc}",
        }
