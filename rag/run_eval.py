"""一条命令跑完全部指标，结果存成 JSON，可和基线对比。"""

import json
from pathlib import Path

from rag.chunking import split, split_by_heading, split_by_section
from rag.gate import is_sufficient
from rag.pipeline import build_index, retrieve
from try_eval import load_cases

THRESHOLD = 2.5
BASELINE_PATH = Path("baseline.json")

SPLITTERS = {
    "by_size": split,
    "by_heading": split_by_heading,
    "by_section": split_by_section,
}


def evaluate(splitter, cases):
    text = Path("corpus/manual.md").read_text(encoding="utf-8")
    index = build_index([{"doc_id": "MANUAL", "text": text}], splitter=splitter)

    hit1 = hit2 = positive = negative = rejected = 0

    for question, fault, section in cases:
        results = retrieve(question, index, candidate_count=2)
        if fault == "无":
            negative += 1
            if not is_sufficient(results, threshold=THRESHOLD):
                rejected += 1
            continue

        positive += 1
        texts = [item["text"] for item in results]
        hit = lambda t: fault in t and section in t
        if texts and hit(texts[0]):
            hit1 += 1
            hit2 += 1
        elif any(hit(t) for t in texts):
            hit2 += 1

    return {
        "chunks": len(index),
        "recall@1": hit1 / positive if positive else 0.0,
        "recall@2": hit2 / positive if positive else 0.0,
        "reject_rate": rejected / negative if negative else 0.0,
    }


def main():
    cases = load_cases(Path("corpus/questions.md"))
    report = {name: evaluate(fn, cases) for name, fn in SPLITTERS.items()}

    print(f"{'切法':<12}{'块数':>5}{'Recall@1':>11}{'Recall@2':>11}{'拒答率':>10}")
    print("-" * 50)
    for name, m in report.items():
        print(
            f"{name:<12}{m['chunks']:>5}"
            f"{m['recall@1']:>10.1%}{m['recall@2']:>11.1%}{m['reject_rate']:>10.1%}"
        )

    BASELINE_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n已写入基线：{BASELINE_PATH}")


if __name__ == "__main__":
    main()