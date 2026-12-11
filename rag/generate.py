"""把检索到的证据变成带引用的答案。

这是 RAG 的最后一步：前面所有环节都只是"找材料"，这里才真正"说话"。

设计要点：
1. 证据带编号送进模型，模型用 [1] [2] 标注依据；
2. 返回结构里包含 cited_ids（编号还原成 doc_id），供下游校验引用真假；
3. 模型只被允许使用给定片段，不允许编造。
"""

import os

MODEL = "deepseek-chat"
MAX_EVIDENCE = 3

# 空结果时的固定回复：不编答案，直接说不知道。
EMPTY_ANSWER = "知识库中没有相关内容，暂时无法回答这个问题。"

_client = None


def _get_client():
    """第一次调用时才读 .env、建客户端。"""
    global _client
    if _client is None:
        from dotenv import load_dotenv
        from openai import OpenAI

        load_dotenv()
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("没有读取到 DEEPSEEK_API_KEY，请检查 .env")

        _client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    return _client


SYSTEM_PROMPT = """你是企业系统故障处理助手。

只能使用用户给出的【知识片段】回答，遵守以下规则：

1. 不允许使用知识片段以外的信息，不允许编造。
2. 每一条结论后面用 [编号] 标注依据，例如 [1]、[2]。
3. 知识片段只说了"可能"，就不能写成"确定"。
4. 如果知识片段没有覆盖用户的问题，直接说"知识库中没有足够依据"，不要推测。
5. 不要编造编号，只能引用给出的编号。

回答用中文，简洁，先给结论，再给处理步骤。"""


def build_context(results: list[dict], max_items: int = MAX_EVIDENCE) -> str:
    """把证据拼成带编号的上下文。

    编号而不是 doc_id 的原因：
    doc_id 可能是 "MANUAL#2" 这种带特殊字符的长串，模型容易抄错；
    用 [1] [2] 这种短编号，模型不容易写错，下游也容易还原。
    """
    lines = []

    for index, item in enumerate(results[:max_items], start=1):
        lines.append(f"[{index}] {item['text']}")

    return "\n\n".join(lines)


def _extract_cited_ids(
    answer: str,
    results: list[dict],
    max_items: int = MAX_EVIDENCE,
) -> list[str]:
    """从答案里找出实际被引用的编号，还原成 doc_id。"""
    cited: list[str] = []

    for index, item in enumerate(results[:max_items], start=1):
        if f"[{index}]" in answer:
            cited.append(item["doc_id"])

    return cited


def generate(
    query: str,
    results: list[dict],
    max_items: int = MAX_EVIDENCE,
) -> dict:
    """把证据生成答案。

    返回：
    {
        "answer": str,          模型输出的答案（空结果时是 EMPTY_ANSWER）
        "cited_ids": list[str], 答案里实际引用的 doc_id
        "context": str,         送进模型的上下文（调试用）
        "status": "ok" | "insufficient",  是否正常生成
        "reason": str,          状态说明；空结果时说明是守卫拦截
    }
    """
    # 空结果守卫：没有证据就直接回固定回复，不要调大模型。
    # 为什么必须在这里拦：build_context([]) 只会拼出空字符串，
    # 模型拿到"空证据 + 请回答"时只能自由发挥，既白花一次 API 调用，
    # 又可能编出一个看似像样的答案。宁可直接说不知道。
    if not results:
        return {
            "answer": EMPTY_ANSWER,
            "cited_ids": [],
            "context": "",
            "status": "insufficient",
            "reason": "检索结果为空，守卫拦截，未调用大模型",
        }

    context = build_context(results, max_items=max_items)

    user_prompt = f"""用户问题：
{query}

知识片段：
{context}

请根据以上知识片段回答。"""

    response = _get_client().chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
    )

    answer = response.choices[0].message.content or ""

    return {
        "answer": answer.strip(),
        "cited_ids": _extract_cited_ids(answer, results, max_items=max_items),
        "context": context,
        "status": "ok",
        "reason": "正常生成",
    }
