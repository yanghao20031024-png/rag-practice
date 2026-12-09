"""评估答案质量：每条故障问一个问题，看生成的答案有没有超出证据。

注意：会真实调用 DeepSeek API（每个问题：1 次生成 + 1 次忠实度评估）。
"""

from pathlib import Path

from rag.chunking import split_by_heading
from rag.faithfulness import check
from rag.gate import DEFAULT_THRESHOLD
from rag.generate import generate
from rag.pipeline import build_index, run
from rag.sufficiency import can_answer

THRESHOLD = DEFAULT_THRESHOLD

QUESTIONS = [
    "使用积分兑换商品时，支付页面提示购物车为空，怎么办",
    "账户里积分够，系统还是说积分不足，兑换不了",
    "点击提交订单没有反应，订单没生成",
    "图片太大传不上去",
    "展会扫码签到后看不到对方是谁",
]

text = Path("corpus/manual.md").read_text(encoding="utf-8")
index = build_index([{"doc_id": "MANUAL", "text": text}], splitter=split_by_heading)

results_all = []

for question in QUESTIONS:
    print("=" * 64)
    print("问题：", question)
    print("=" * 64)

    result = run(question, index, threshold=THRESHOLD, checker=can_answer)

    if result["status"] != "ok":
        print("系统拒答：", result["reason"], "\n")
        continue

    output = generate(question, result["results"])
    report = check(question, output["answer"], result["results"])

    print(f"忠实度：{report['faithfulness']:.0%}"
          f"（{report['supported']}/{report['total']} 条声明有依据）")

    if report["unsupported"]:
        print("无依据的声明：")
        for claim in report["unsupported"]:
            print("  -", claim)
    else:
        print("无依据的声明：无")

    print()
    results_all.append(report)

print("=" * 64)
if results_all:
    total_claims = sum(r["total"] for r in results_all)
    total_supported = sum(r["supported"] for r in results_all)
    average = total_supported / total_claims if total_claims else 0.0
    print(f"整体忠实度：{average:.1%}（{total_supported}/{total_claims} 条声明有依据）")
    print(f"参与评估的问题数：{len(results_all)}")
