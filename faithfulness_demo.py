#Faithfulness  {忠实度} 评估器
import os
import json
from dotenv import load_dotenv
from openai import OpenAI


# 1. 读取 API 配置
load_dotenv()

api_key = os.getenv("DEEPSEEK_API_KEY")

if not api_key:
    raise ValueError("没有读取到 DEEPSEEK_API_KEY，请检查 .env 文件")


# 2. 初始化 DeepSeek
client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com"
)


# 3. Faithfulness 评估函数
def evaluate_faithfulness(question, context, answer):

    prompt = f"""
你是一个严格的 RAG 答案忠实度评估专家。

请判断答案中的事实是否得到检索知识的支持。

【用户问题】
{question}

【检索知识】
{context}

【模型生成的答案】
{answer}

【评估规则】

1. 逐条检查答案中的事实性声明。
2. 每条事实必须能够从检索知识中找到依据。
3. 知识中说“可能”，答案不能改成“确定”。
4. 知识只描述系统流程，答案不能推断本次故障一定由该流程异常导致。
5. 建议性语句不需要当作已发生的事实。
6. 不允许使用检索知识之外的信息证明答案正确。

【评分标准】

5分：所有事实性声明均有证据支持。
4分：基本忠实，只有轻微表达偏差。
3分：部分事实有依据，但存在明显无依据声明。
2分：存在多条重要的无依据声明。
1分：答案大部分事实都无法得到证据支持。

【返回格式】

必须返回合法 JSON，不要输出其他内容。

{{
    "score": 1,
    "supported_claims": [],
    "unsupported_claims": [],
    "reason": "评分理由"
}}
"""

    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": "你是严谨的 RAG Faithfulness 评估器。"
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0
    )

    result_text = response.choices[0].message.content

    # 4. 解析 JSON
    result = json.loads(result_text)

    score = result.get("score")
    supported_claims = result.get("supported_claims")
    unsupported_claims = result.get("unsupported_claims")
    reason = result.get("reason")

    # 5. 检查返回数据
    if not isinstance(score, int) or isinstance(score, bool):
        raise ValueError("score 必须是整数")

    if score < 1 or score > 5:
        raise ValueError("score 必须在 1 到 5 之间")

    if not isinstance(supported_claims, list):
        raise ValueError("supported_claims 必须是列表")

    if not isinstance(unsupported_claims, list):
        raise ValueError("unsupported_claims 必须是列表")

    if not isinstance(reason, str):
        raise ValueError("reason 必须是字符串")

    # 6. 由程序统一判断是否通过
    is_faithful = (
        score >= 4
        and len(unsupported_claims) == 0
    )

    return {
        "score": score,
        "is_faithful": is_faithful,
        "supported_claims": supported_claims,
        "unsupported_claims": unsupported_claims,
        "reason": reason
    }


# 7. 测试知识
question = "直播结束后，为什么日历没有显示当天的数据？"

context = """
BUG-002：直播结束后，日历中没有显示当天的直播数据。

BUG-004：直播数据接口发生超时，可能导致页面无法正常显示直播数据。

BUG-005：直播结束后，系统需要通过数据同步任务更新直播记录。
"""


# 8. 测试答案
answer_a = """
直播结束后，日历没有显示当天的数据，
是因为直播数据接口发生了超时，
导致数据无法正常显示。
"""

answer_b = """
目前知识库确认了直播结束后日历没有显示当天数据的现象。

BUG-004说明，直播数据接口超时可能导致页面无法正常显示。
BUG-005说明，系统需要通过数据同步任务更新直播记录。

建议检查接口是否超时，以及数据同步任务是否正常执行。
目前还没有证据确认本次故障的具体根因。
"""


# 9. 执行测试
if __name__ == "__main__":

    test_cases = [
        ("答案 A（可能存在过度推断）", answer_a),
        ("答案 B（保留证据边界）", answer_b)
    ]

    for name, answer in test_cases:

        print("\n==========", name, "==========")

        result = evaluate_faithfulness(
            question,
            context,
            answer
        )

        print("忠实度分数：", result["score"])
        print("是否通过：", result["is_faithful"])

        print("有证据支持的结论：")
        for claim in result["supported_claims"]:
            print("-", claim)

        print("缺乏证据支持的结论：")
        for claim in result["unsupported_claims"]:
            print("-", claim)

        print("评估理由：", result["reason"])
