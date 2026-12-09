"""完整链路演示：一句话进去，答案出来。

这是你的系统的"门面"——前面所有模块都是零件，这里才是能给别人看的东西。

顺序很重要：
    检索 → 精排 → 门控 → （只有门控通过）→ 生成
如果先生成再判断，等于先花了钱再决定要不要答案。
"""

from pathlib import Path

from rag.chunking import split_by_heading
from rag.gate import DEFAULT_THRESHOLD
from rag.generate import generate
from rag.pipeline import build_index, run
from rag.sufficiency import can_answer

THRESHOLD = DEFAULT_THRESHOLD

QUESTIONS = [
    "点击提交订单没有反应，订单没生成",
    "用户积分丢失",
    "今天中午吃什么",
]


def main() -> None:
    text = Path("corpus/manual.md").read_text(encoding="utf-8")
    index = build_index([{"doc_id": "MANUAL", "text": text}], splitter=split_by_heading)

    print(f"知识库：{len(index)} 块\n")

    for question in QUESTIONS:
        print("=" * 64)
        print("用户问题：", question)
        print("=" * 64)

        # ①~⑤：检索 → 精排 → 两级门控
        result = run(
            question,
            index,
            threshold=THRESHOLD,
            checker=can_answer,
        )

        if result["status"] != "ok":
            print("系统回答：无法回答")
            print("原因：", result["reason"])
            print(f"（在「{result['stage']}」这道闸被拦下，没有调用生成模型）\n")
            continue

        # ⑥：生成答案
        output = generate(question, result["results"])

        print("系统回答：")
        print(output["answer"])
        print("\n引用来源：", output["cited_ids"])
        print("是否经过 LLM 复核：", "是" if result["reviewed"] else "否")
        print()


if __name__ == "__main__":
    main()
