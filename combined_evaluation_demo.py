
# RAG 双指标联合评估
# Answer Relevancy（答案相关性）
# Faithfulness（忠实度）

from answer_relevancy_demo import evaluate_answer_relevancy
from faithfulness_demo import evaluate_faithfulness


# 1. 联合评估函数
def evaluate_rag_answer(question, context, answer):

    print("\n正在进行 Answer Relevancy（答案相关性）评估...")

    relevancy_result = evaluate_answer_relevancy(
        question,
        answer
    )

    print("正在进行 Faithfulness（忠实度）评估...")

    faithfulness_result = evaluate_faithfulness(
        question,
        context,
        answer
    )

    # 2. 联合判断
    # 两项都通过，最终才通过
    is_passed = (
        relevancy_result["is_relevant"]
        and faithfulness_result["is_faithful"]
    )

    return {
        "relevancy": relevancy_result,
        "faithfulness": faithfulness_result,
        "is_passed": is_passed
    }


# 3. 测试问题
question = "直播结束后，为什么日历没有显示当天的数据？"


# 4. 检索知识
context = """
BUG-002：直播结束后，日历中没有显示当天的直播数据。

BUG-004：直播数据接口发生超时，可能导致页面无法正常显示直播数据。

BUG-005：直播结束后，系统需要通过数据同步任务更新直播记录。
"""


# 5. 准备测试答案
test_cases = [
    {
        "name": "答案 A（切题但过度推断）",
        "answer": """
直播结束后，日历没有显示当天的数据，
是因为直播数据接口发生了超时，
导致数据无法正常显示。
"""
    },
    {
        "name": "答案 B（切题且保留证据边界）",
        "answer": """
目前知识库确认了直播结束后日历没有显示当天数据的现象。

BUG-004说明，直播数据接口超时可能导致页面无法正常显示。
BUG-005说明，系统需要通过数据同步任务更新直播记录。

建议检查接口是否超时，以及数据同步任务是否正常执行。
目前还没有证据确认本次故障的具体根因。
"""
    },
    {
        "name": "答案 C（答非所问）",
        "answer": """
直播日历支持修改背景颜色和字体。
管理员可以通过后台调整日历页面的展示效果，
以满足不同业务部门的视觉需求。
"""
    }
]


# 6. 执行联合评估
if __name__ == "__main__":

    print("\n========== RAG 双指标联合评估开始 ==========")

    for case in test_cases:

        print("\n" + "=" * 50)
        print(case["name"])
        print("=" * 50)

        result = evaluate_rag_answer(
            question,
            context,
            case["answer"]
        )

        relevancy = result["relevancy"]
        faithfulness = result["faithfulness"]

        print("\n---------- 评估结果 ----------")

        print(
            "Answer Relevancy（答案相关性）：",
            relevancy["score"],
            "/ 5"
        )

        print(
            "相关性是否通过：",
            relevancy["is_relevant"]
        )

        print(
            "Faithfulness（忠实度）：",
            faithfulness["score"],
            "/ 5"
        )

        print(
            "忠实度是否通过：",
            faithfulness["is_faithful"]
        )

        print(
            "缺乏证据支持的结论：",
            faithfulness["unsupported_claims"]
        )

        print("\n---------- 最终判断 ----------")

        if result["is_passed"]:
            print("最终结果：通过")
        else:
            print("最终结果：不通过")

    print("\n========== 联合评估结束 ==========")
