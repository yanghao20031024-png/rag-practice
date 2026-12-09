"""一条命令跑完全部指标，并和上一次的基线对比。

四个指标：
- recall@1 / recall@2 : 检索找得准不准
- answerable_rate     : 正样本里有多少条能通过门控（反映"漏答"）
- reject_rate         : 负样本里有多少条被正确拒绝（反映"误答"）

两份文件：
- baseline.json : 合格的基线，只在确认变好时手动更新
- latest.json   : 每次运行的结果，自动覆盖

为什么不自动更新 baseline：
如果每次跑完都覆盖，退步后的低分就成了新基线，
下次对比就"看不出退步"，回归测试等于没有。
"""

import json
from pathlib import Path

from rag.chunking import split, split_by_heading, split_by_section
from rag.gate import DEFAULT_THRESHOLD, is_sufficient
from rag.pipeline import build_index, retrieve
from rag.dataset import load_cases

THRESHOLD = DEFAULT_THRESHOLD
BASELINE_PATH = Path("baseline.json")
LATEST_PATH = Path("latest.json")

METRICS = ("recall@1", "recall@2", "answerable_rate", "reject_rate")

SPLITTERS = {
    "by_size": split,
    "by_heading": split_by_heading,
    "by_section": split_by_section,
}


def evaluate(splitter, cases):
    text = Path("corpus/manual.md").read_text(encoding="utf-8")
    index = build_index([{"doc_id": "MANUAL", "text": text}], splitter=splitter)

    hit1 = 0
    hit2 = 0
    answerable = 0
    positive = 0
    negative = 0
    rejected = 0

    for question, fault, section in cases:
        results = retrieve(question, index, candidate_count=2)

        # 检索分数闸的判断
        passed = is_sufficient(results, threshold=THRESHOLD)

        if fault == "无":
            negative += 1
            if not passed:
                rejected += 1
            continue

        positive += 1
        if passed:
            answerable += 1

        texts = [item["text"] for item in results]

        def hit(text: str) -> bool:
            return fault in text and section in text

        if texts and hit(texts[0]):
            hit1 += 1
            hit2 += 1
        elif any(hit(text) for text in texts):
            hit2 += 1

    return {
        "chunks": len(index),
        "recall@1": hit1 / positive if positive else 0.0,
        "recall@2": hit2 / positive if positive else 0.0,
        "answerable_rate": answerable / positive if positive else 0.0,
        "reject_rate": rejected / negative if negative else 0.0,
    }


def compare(old: dict, new: dict) -> list[str]:
    """对比两轮结果，返回退步和改善的描述。"""
    regressions = []
    improvements = []

    for name in new:
        if name not in old:
            continue
        for metric in METRICS:
            before = old[name].get(metric)
            after = new[name].get(metric)

            # 旧基线里可能没有这个指标（比如后来新增的），跳过而不是崩掉
            if before is None or after is None:
                continue

            delta = after - before

            # 变化小于 1 个百分点不算变化（避免浮点噪声）
            if abs(delta) < 0.01:
                continue

            line = f"{name} / {metric}: {before:.1%} → {after:.1%} ({delta:+.1%})"
            if delta < 0:
                regressions.append(line)
            else:
                improvements.append(line)

    return regressions, improvements


def print_report(report: dict) -> None:
    print(
        f"{'切法':<12}{'块数':>6}{'Recall@1':>11}{'Recall@2':>11}"
        f"{'可答率':>10}{'拒答率':>10}"
    )
    print("-" * 62)
    for name, metrics in report.items():
        print(
            f"{name:<12}{metrics['chunks']:>6}"
            f"{metrics['recall@1']:>10.1%}"
            f"{metrics['recall@2']:>11.1%}"
            f"{metrics['answerable_rate']:>10.1%}"
            f"{metrics['reject_rate']:>10.1%}"
        )


def main() -> None:
    cases = load_cases(Path("corpus/questions.md"))

    # 先把关键配置打出来：这样输出本身就证明了"跑的是哪套参数"，
    # 避免改了没保存、却以为在测新配置
    print(f"配置：分数闸 THRESHOLD = {THRESHOLD}，问题数 = {len(cases)}")
    print()

    report = {name: evaluate(fn, cases) for name, fn in SPLITTERS.items()}

    print_report(report)
    print()

    if BASELINE_PATH.exists():
        old = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
        regressions, improvements = compare(old, report)

        if regressions:
            print("⚠ 发现退步：")
            for line in regressions:
                print("   -", line)

        if improvements:
            print("✓ 发现改善：")
            for line in improvements:
                print("   +", line)

        if not regressions and not improvements:
            print("与基线一致，无变化。")
    else:
        print("未找到基线，本次结果作为初始基线。")
        BASELINE_PATH.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"已写入：{BASELINE_PATH.resolve()}")

    LATEST_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n本次结果已写入：{LATEST_PATH.resolve()}")


if __name__ == "__main__":
    main()
