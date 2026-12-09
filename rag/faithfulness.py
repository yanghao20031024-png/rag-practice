"""忠实度评估：答案里的每句话，在证据里找不找得到依据。

和检索评估的区别：
- 检索评估（Recall@K）：材料找得对不对
- 忠实度（Faithfulness）：答案有没有超出材料

设计决定：不让模型直接打分，只让它判断"每条声明有没有依据"。
分数由代码算（supported / total）——因为模型给的分数不可复现，
而"这条声明有依据 / 没依据"是可以数出来的。
"""

import json
import os

MODEL = "deepseek-chat"
MAX_EVIDENCE = 3

_client = None


def _get_client():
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


SYSTEM_PROMPT = """你是严格的 RAG 忠实度评估器。

任务：把【答案】拆成一条条独立的事实性声明，逐条判断能否在【知识片段】中找到依据。

判断规则：
1. 只有知识片段明确写了，才算有依据。
2. 常识性补充、因果推测（例如片段只说"可能"，答案说"就是它导致的"）算无依据。
3. 处理步骤如果来自片段的处理方案，算有依据。
4. 答案里"目前无法确定""证据不足"这类说明，算有依据（它是在忠实描述证据边界）。

只返回 JSON：
{"claims": [{"claim": "声明原文", "supported": true 或 false}]}

不要输出 JSON 以外的内容。如果答案里没有任何事实性声明，返回 {"claims": []}。"""


def _extract_claims(query: str, answer: str, results: list[dict]) -> list[dict]:
    """让模型拆解声明并逐条判断。"""
    evidence_text = "\n\n".join(
        f"[{index}] {item['text']}"
        for index, item in enumerate(results[:MAX_EVIDENCE], start=1)
    )

    user_prompt = f"""用户问题：
{query}

知识片段：
{evidence_text}

答案：
{answer}
"""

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
        raise ValueError("评估器返回空内容")

    data = json.loads(content)
    claims = data.get("claims")

    if not isinstance(claims, list):
        raise ValueError("claims 必须是列表")

    cleaned = []
    for item in claims:
        if not isinstance(item, dict):
            continue
        text = item.get("claim")
        if not isinstance(text, str) or not text.strip():
            continue
        cleaned.append({"claim": text.strip(), "supported": item.get("supported") is True})

    return cleaned


def check(query: str, answer: str, results: list[dict]) -> dict:
    """计算一条答案的忠实度。

    返回：
    {
        "total": 声明总数,
        "supported": 有依据的条数,
        "faithfulness": 有依据比例（0~1）,
        "unsupported": 无依据的声明列表,
    }

    注意：分数完全由数出来，不是模型给的。
    """
    if not answer.strip():
        return {"total": 0, "supported": 0, "faithfulness": 0.0, "unsupported": []}

    claims = _extract_claims(query, answer, results)

    total = len(claims)
    supported = sum(1 for item in claims if item["supported"])
    unsupported = [item["claim"] for item in claims if not item["supported"]]

    return {
        "total": total,
        "supported": supported,
        "faithfulness": supported / total if total else 1.0,
        "unsupported": unsupported,
    }
