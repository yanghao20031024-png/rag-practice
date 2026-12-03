
import os
import json
from dotenv import load_dotenv
from openai import OpenAI


# 1. 读取 .env 配置
load_dotenv()

api_key = os.getenv("DEEPSEEK_API_KEY")

if not api_key:
    raise ValueError(
        "没有读取到 DEEPSEEK_API_KEY，请检查项目根目录下的 .env 文件"
    )


# 2. 初始化 DeepSeek 客户端
client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com"
)


# 3. 定义答案相关性评估函数


def evaluate_answer_relevancy(question, answer):

    prompt = f"""
你是一个专业的 RAG 答案相关性评估专家。

你的唯一任务是：判断答案在语义上是否回应了用户的问题。

【用户问题】
{question}

【RAG生成的答案】
{answer}

【最高优先级：评估边界】

你只评价 Answer Relevancy（答案相关性），不评价：
1. 答案中的事实是否真实。
2. 答案是否有知识库证据支持。
3. 引用的知识 ID 是否正确。
4. 答案是否存在错误推断。
5. 答案是否准确找到了故障根因。

以上问题全部交给 Faithfulness（忠实度）评估器处理。

【必须遵守的判断规则】

1. 假设答案中的事实暂时都是真的，只判断它是否回应了用户的问题。
2. 如果用户询问故障原因，答案明确给出了某个原因，即使这个原因没有证据支持，只要它确实回应了故障原因这个问题，相关性仍然可以是5分。
3. 如果答案说明目前无法确认根因，并提供与问题直接相关的排查方向，仍然可以获得5分。
4. 不允许因为答案存在事实错误、无依据推断、引用错误或缺少证据而降低相关性评分。
5. 如果答案只包含相同关键词，却讨论了其他功能，应降低评分。
6. 如果答案没有覆盖用户真正想了解的核心问题，应根据遗漏程度降低评分。

【对照示例】

用户问题：
直播结束后，为什么日历没有显示当天的数据？

答案A：
本次问题是因为数据同步任务执行失败，导致当天数据没有显示。

判断：
即使这个原因未经证据证实，答案仍然直接回应了用户询问的故障原因。
相关性应为5分。
事实是否有依据，应由 Faithfulness 评估器判断。

答案B：
后台支持修改日历的展示颜色和字体。

判断：
虽然提到了日历，但没有回答数据为什么没有显示。
相关性应为1分。

答案C：
目前无法确认具体根因，建议检查直播数据接口是否超时，以及数据同步任务是否正常执行。

判断：
直接回应了故障原因问题，也提供了相关排查方向。
相关性应为5分。

【评分标准】

5分：直接回应核心问题，核心需求得到充分覆盖。
4分：基本回应核心问题，但有少量遗漏。
3分：部分回应问题，遗漏了比较重要的需求。
2分：只有少量内容与问题相关，大部分内容偏离。
1分：完全答非所问。

【输出要求】

必须返回合法 JSON，不允许输出 Markdown 或其他解释。

{{
    "score": 1,
    "is_relevant": false,
    "reason": "只说明答案是否回应问题，不评价事实正确性"
}}
"""

    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": "你只负责评价答案与问题的语义相关性。绝对不能将事实正确性、证据充分性或引用准确性混入相关性评分。"
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0
    )

    result_text = response.choices[0].message.content

    result = json.loads(result_text)

    score = result.get("score")
    reason = result.get("reason")

    if not isinstance(score, int) or isinstance(score, bool):
        raise ValueError("评分必须是整数")

    if score < 1 or score > 5:
        raise ValueError("评分必须在 1 到 5 之间")

    if not isinstance(reason, str):
        raise ValueError("reason 必须是字符串")

    # 由程序统一决定是否合格
    is_relevant = score >= 4

    return {
        "score": score,
        "is_relevant": is_relevant,
        "reason": reason
    }




# 6. 测试数据
question = "直播结束后，为什么日历没有显示当天的数据？"

answer_a = """
直播结束后，日历没有显示当天的数据。
建议检查直播数据接口是否超时，
以及直播结束后的数据同步任务是否正常执行。
目前知识库没有证据确认具体根因。
"""

answer_b = """
直播日历支持修改背景颜色和字体。
管理员可以通过后台调整日历页面的展示效果，
以满足不同业务部门的视觉需求。
"""


# 7. 执行评估

if __name__ == "__main__":

    question = "直播结束后，为什么日历没有显示当天的数据？"

    test_cases = [
        {
            "name": "答案 A",
            "answer": answer_a,
            "human_score": 5
        },
        {
            "name": "答案 B",
            "answer": answer_b,
            "human_score": 1
        }
    ]

    total_error = 0
    model_scores = []

    print("\n========== Answer Relevancy 评估 ==========")

    for case in test_cases:

        print("\n==========", case["name"], "==========")

        result = evaluate_answer_relevancy(
            question,
            case["answer"]
        )

        human_score = case["human_score"]
        model_score = result["score"]

        # 计算单题绝对误差
        error = abs(human_score - model_score)

        total_error += error
        model_scores.append(model_score)

        print("人工评分：", human_score)
        print("模型评分：", model_score)
        print("绝对误差：", error)
        print("是否合格：", result["is_relevant"])
        print("评分理由：", result["reason"])

    # 计算平均绝对误差 MAE
    mae = total_error / len(test_cases)

    print("\n========== MAE 评估汇总 ==========")
    print("测试样本数量：", len(test_cases))
    print("人工评分：", [case["human_score"] for case in test_cases])
    print("模型评分：", model_scores)
    print("累计绝对误差：", total_error)
    print("MAE（平均绝对误差）：", round(mae, 2))
