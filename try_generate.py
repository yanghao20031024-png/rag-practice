"""验证生成环节：给定问题，出答案，并检查引用是否真实存在。

注意：会真实调用 DeepSeek API。
"""

from pathlib import Path

from rag.chunking import split_by_heading
from rag.generate import generate
from rag.pipeline import build_index, retrieve

text = Path("corpus/manual.md").read_text(encoding="utf-8")
index = build_index([{"doc_id": "MANUAL", "text": text}], splitter=split_by_heading)

QUESTION = "点击提交订单没有反应，订单没生成"

results = retrieve(QUESTION, index, candidate_count=3)

print("检索到的证据：")
for item in results:
    print(f"  {item['score']:7.3f}  {item['doc_id']}")

print("\n" + "=" * 60)
print("生成的答案：")
print("=" * 60)

output = generate(QUESTION, results)
print(output["answer"])

print("\n" + "=" * 60)
print("引用校验：")
print("=" * 60)
print("答案引用到的 doc_id：", output["cited_ids"])

all_ids = {item["doc_id"] for item in results}
invalid = [cited for cited in output["cited_ids"] if cited not in all_ids]
print("不存在的引用：", invalid if invalid else "无")
