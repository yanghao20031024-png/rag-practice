"""RAG 检索评估：三种切法，同一批问题，算 Recall@1 / Recall@2 / 拒答率。

指标含义：
- Recall@1：只取第 1 名时，答对的比例
- Recall@2：取前 2 名时，答对的比例
- 拒答率：手册里没有答案的问题，被正确拒绝的比例

命中判定（重要）：
一个块必须**同时**包含期望的故障编号和期望的小节名，才算命中。
只判"故障编号"是不够的——按小节切之后，同一条故障的 4 块都含编号，
那样任何一块都算对，测不出"答案有没有被切走"。
"""

from pathlib import Path

from rag.chunking import split, split_by_heading, split_by_section
from rag.gate import DEFAULT_THRESHOLD, is_sufficient
from rag.pipeline import build_index, retrieve

QUESTIONS_PATH = Path("corpus/questions.md")


def load_cases(path: Path) -> list[tuple[str, str, str]]:
    """从 markdown 表格里读问题集：返回 [(问题, 故障, 小节), ...]。"""
    cases: list[tuple[str, str, str]] = []

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        if line.startswith("| 问题") or set(line) <= set("|-: "):
            continue

        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) >= 3:
            cases.append((cells[0], cells[1], cells[2]))

    return cases


def _is_hit(text: str, fault: str, section: str) -> bool:
    """块里必须同时出现故障编号和小节名。"""
    return fault in text and section in text


def evaluate(index: list[dict], cases: list[tuple[str, str, str]], top_k: int = 2) -> dict:
    hit1 = 0
    hit2 = 0
    positive = 0
    negative = 0
    rejected = 0
    misses: list[str] = []

    for question, fault, section in cases:
        results = retrieve(question, index, candidate_count=top_k)

        if fault == "无":
            negative += 1
            if not is_sufficient(results, threshold=DEFAULT_THRESHOLD):
                rejected += 1
            continue

        positive += 1
        texts = [item["text"] for item in results]

        if texts and _is_hit(texts[0], fault, section):
            hit1 += 1
            hit2 += 1
        elif any(_is_hit(text, fault, section) for text in texts):
            hit2 += 1
            misses.append(f"{question}（只命中第 2 名）")
        else:
            misses.append(f"{question}（未命中：期望 {fault}/{section}）")

    return {
        "positive": positive,
        "negative": negative,
        "recall@1": hit1 / positive if positive else 0.0,
        "recall@2": hit2 / positive if positive else 0.0,
        "reject_rate": rejected / negative if negative else 0.0,
        "misses": misses,
    }


def main() -> None:
    cases = load_cases(QUESTIONS_PATH)
    text = Path("corpus/manual.md").read_text(encoding="utf-8")
    raw = [{"doc_id": "MANUAL", "text": text}]

    print(f"问题数：{len(cases)}")
    print("正在建索引（三种切法）...")

    splitters = {
        "按字数切": split,
        "按标题切": split_by_heading,
        "按小节切": split_by_section,
    }

    for label, splitter in splitters.items():
        index = build_index(raw, splitter=splitter)
        report = evaluate(index, cases)

        print(f"\n{'=' * 58}")
        print(f"{label}（{len(index)} 块）")
        print("=" * 58)
        print(f"  Recall@1  : {report['recall@1']:.1%}")
        print(f"  Recall@2  : {report['recall@2']:.1%}")
        print(f"  拒答率    : {report['reject_rate']:.1%}")

        if report["misses"]:
            print("\n  未命中：")
            for miss in report["misses"]:
                print(f"    - {miss}")


if __name__ == "__main__":
    main()
