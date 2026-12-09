"""一道闸 vs 两道闸：同一批问题，看第二道判断改变了什么。

注意：本脚本会真实调用 DeepSeek API（每个过线的样本一次调用）。
"""

from pathlib import Path

from rag.chunking import split_by_heading
from rag.gate import DEFAULT_THRESHOLD, is_sufficient
from rag.pipeline import build_index, retrieve
from rag.sufficiency import can_answer
from rag.dataset import load_cases

THRESHOLD = DEFAULT_THRESHOLD

text = Path("corpus/manual.md").read_text(encoding="utf-8")
index = build_index([{"doc_id": "MANUAL", "text": text}], splitter=split_by_heading)
cases = load_cases(Path("corpus/questions.md"))

single_wrong = 0
single_missed = 0
double_wrong = 0
double_missed = 0

print(f"阈值 = {THRESHOLD}\n")
print(f"{'期望':<4}{'分数':>8}  {'一道闸':<8}{'二道闸':<8}问题")
print("-" * 78)

for question, fault, _section in cases:
    results = retrieve(question, index, candidate_count=3)
    score = results[0]["score"] if results else 0.0
    expect_answer = fault != "无"

    # 一道闸：只看分数
    pass1 = is_sufficient(results, threshold=THRESHOLD)

    # 二道闸：分数过线后再让 LLM 判断
    pass2 = pass1
    llm_note = "—"
    if pass1:
        verdict = can_answer(question, results)
        pass2 = verdict["can_answer"]
        llm_note = "是" if pass2 else "否"

    if expect_answer and not pass1:
        single_missed += 1
    if not expect_answer and pass1:
        single_wrong += 1
    if expect_answer and not pass2:
        double_missed += 1
    if not expect_answer and pass2:
        double_wrong += 1

    mark = "" if pass2 == expect_answer else "  ← 错"
    print(
        f"{'答' if expect_answer else '拒':<4}"
        f"{score:8.3f}  "
        f"{'放行' if pass1 else '拒绝':<8}"
        f"{'放行' if pass2 else '拒绝':<8}"
        f"{question}{mark}"
    )

print()
print("=" * 60)
print(f"{'':<14}{'误答':>8}{'漏答':>8}")
print(f"{'一道闸':<12}{single_wrong:>9}{single_missed:>9}")
print(f"{'两道闸':<12}{double_wrong:>9}{double_missed:>9}")
