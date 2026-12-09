"""分级门控验证：只在擦边区调用 LLM，看效果是否不变、调用次数是否下降。

对比基准（上一轮实测，全量复核）：
    误答 0，漏答 0，LLM 调用 16 次

本轮：分数 >= 4.0 直接放行，只对 [2.5, 4.0) 调用 LLM。
"""

from pathlib import Path

from rag.chunking import split_by_heading
from rag.gate import DEFAULT_THRESHOLD
from rag.pipeline import DEFAULT_REVIEW_BELOW, build_index, run
from rag.sufficiency import can_answer
from rag.dataset import load_cases

THRESHOLD = DEFAULT_THRESHOLD

text = Path("corpus/manual.md").read_text(encoding="utf-8")
index = build_index([{"doc_id": "MANUAL", "text": text}], splitter=split_by_heading)
cases = load_cases(Path("corpus/questions.md"))

wrong = 0
missed = 0
reviewed_count = 0

print(f"分数闸 = {THRESHOLD}   复核线 = {DEFAULT_REVIEW_BELOW}\n")
print(f"{'期望':<4}{'结果':<6}{'复核':<6}问题")
print("-" * 70)

for question, fault, _section in cases:
    result = run(
        question,
        index,
        threshold=THRESHOLD,
        checker=can_answer,
        review_below=DEFAULT_REVIEW_BELOW,
    )

    answered = result["status"] == "ok"
    expect_answer = fault != "无"
    if result["reviewed"]:
        reviewed_count += 1

    if expect_answer and not answered:
        missed += 1
    if not expect_answer and answered:
        wrong += 1

    mark = "" if answered == expect_answer else "  ← 错"
    print(
        f"{'答' if expect_answer else '拒':<4}"
        f"{'答' if answered else '拒':<6}"
        f"{'是' if result['reviewed'] else '否':<6}"
        f"{question}{mark}"
    )

print()
print("=" * 60)
print(f"  误答：{wrong}    漏答：{missed}")
print(f"  LLM 调用次数：{reviewed_count}（上一轮全量复核是 16 次）")
