"""对比两种切法的检索效果：同一个问题，看各自召回什么。"""

from pathlib import Path

from rag.chunking import split, split_by_heading
from rag.pipeline import build_index, retrieve

text = Path("corpus/manual.md").read_text(encoding="utf-8")
raw = [{"doc_id": "MANUAL", "text": text}]

print("正在建两个索引...")
by_size = build_index(raw, splitter=split)
by_heading = build_index(raw, splitter=split_by_heading)

print(f"按字数切：{len(by_size)} 块")
print(f"按标题切：{len(by_heading)} 块\n")

QUESTIONS = [
    "购物车为空怎么验证修好了",
    "订单提交失败怎么处理",
    "图片上传失败是什么原因",
]

for question in QUESTIONS:
    print("=" * 62)
    print("问题：", question)
    print("=" * 62)

    for label, index in (("按字数切", by_size), ("按标题切", by_heading)):
        results = retrieve(question, index, candidate_count=2)
        print(f"\n  【{label}】")
        for rank, item in enumerate(results, start=1):
            head = item["text"].replace("\n", " ")[:50]
            print(f"    {rank}. {item['score']:7.3f}  {head}")

    print()
