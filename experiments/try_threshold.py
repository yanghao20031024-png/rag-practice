"""阈值标定：把正负样本的最高分排在一起，看能不能画出一条线把它们分开。

问题集从 corpus/questions.md 读取，不在本文件里硬编码——
否则改了 problems.md 这里的脚本还在跑旧数据，得出的结论是假的。
"""

from pathlib import Path

from rag.chunking import split_by_heading
from rag.pipeline import build_index, retrieve
from rag.dataset import load_cases

text = Path("corpus/manual.md").read_text(encoding="utf-8")
index = build_index([{"doc_id": "MANUAL", "text": text}], splitter=split_by_heading)

cases = load_cases(Path("corpus/questions.md"))

positive_scores = []
negative_scores = []

for question, fault, _section in cases:
    results = retrieve(question, index, candidate_count=1)
    if not results:
        continue

    score = results[0]["score"]

    if fault == "无":
        negative_scores.append((score, question))
    else:
        positive_scores.append((score, question, fault))

print("=" * 70)
print("正样本最高分（应该答）—— 从低到高")
print("=" * 70)
for score, question, fault in sorted(positive_scores):
    print(f"  {score:7.3f}  {fault}  {question}")

print()
print("=" * 70)
print("负样本最高分（应该拒）—— 从高到低")
print("=" * 70)
for score, question in sorted(negative_scores, reverse=True):
    print(f"  {score:7.3f}  {question}")

lowest_positive = min(score for score, _, _ in positive_scores)
highest_negative = max(score for score, _ in negative_scores)

print()
print("=" * 70)
print(f"正样本最低分：{lowest_positive:.3f}")
print(f"负样本最高分：{highest_negative:.3f}")
if lowest_positive > highest_negative:
    print(
        f"→ 可以分开。阈值取 ({highest_negative:.3f}, {lowest_positive:.3f}) 之间任一值"
    )
else:
    print("→ 分不开！存在重叠，没有单一阈值能同时做到不误答、不漏答")

print()
print("=" * 70)
print("不同阈值的代价")
print("=" * 70)
print(f"  {'阈值':>6}  {'漏答':>6}  {'误答':>6}")
for threshold in (0.0, 1.0, 2.0, 2.5, 2.862, 3.0, 3.5, 4.0, 5.0):
    missed = sum(1 for score, _, _ in positive_scores if score < threshold)
    wrong = sum(1 for score, _ in negative_scores if score >= threshold)
    print(f"  {threshold:6.3f}  {missed:6d}  {wrong:6d}")
