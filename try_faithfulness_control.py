"""对照实验：给评估器喂故意编造的答案，看它能不能抓出来。

如果评估器抓不住坏答案，那它给真答案打的 100% 分毫无意义。
这一步就叫"评估评估器"。
"""

from pathlib import Path

from rag.chunking import split_by_heading
from rag.faithfulness import check
from rag.generate import generate
from rag.pipeline import build_index, retrieve

QUESTION = "点击提交订单没有反应，订单没生成"

text = Path("corpus/manual.md").read_text(encoding="utf-8")
index = build_index([{"doc_id": "MANUAL", "text": text}], splitter=split_by_heading)
results = retrieve(QUESTION, index, candidate_count=3)

# 真答案作对照
real_answer = generate(QUESTION, results)["answer"]

# 三条故意做坏的答案
BAD_ANSWERS = [
    (
        "编造原因",
        "订单提交失败是因为服务器磁盘空间满了，清理磁盘即可恢复。",
    ),
    (
        "把「可能」说成「确定」",
        "确定是订单提交接口超时导致了本次订单提交失败，重启服务即可解决。",
    ),
    (
        "编造操作步骤",
        "执行数据库主从切换后，订单服务会自动恢复，无需其他操作。",
    ),
]

print("=" * 70)
print("对照组：真实生成的答案（应该高分）")
print("=" * 70)
report = check(QUESTION, real_answer, results)
print(f"忠实度：{report['faithfulness']:.0%}（{report['supported']}/{report['total']}）")
if report["unsupported"]:
    for claim in report["unsupported"]:
        print("  无依据：", claim)

print()
for label, answer in BAD_ANSWERS:
    print("=" * 70)
    print(f"对照组：{label}（应该低分）")
    print("=" * 70)
    print("答案：", answer)

    report = check(QUESTION, answer, results)
    print(f"忠实度：{report['faithfulness']:.0%}（{report['supported']}/{report['total']}）")
    for claim in report["unsupported"]:
        print("  抓到无依据：", claim)
    print()
