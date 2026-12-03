"""验证 rrf_fuse：拿基线里的真实召回结果重算一遍，看能否复现。

数据来源：F:\job-hunt\probe\before-01.txt 里"直播结束后日历没有数据"那一题。
基线实际输出：['BUG-002', 'BUG-005', 'BUG-004', 'BUG-006']
"""

from rag.retrieval import rrf_fuse

vector = ["BUG-002", "BUG-005", "BUG-004", "BUG-006"]
bm25 = ["BUG-002", "BUG-004", "BUG-005", "BUG-006"]

print(f"{'分数':>10}  ID")
print("-" * 30)
for doc_id, score in rrf_fuse([vector, bm25]):
    print(f"{score:10.6f}  {doc_id}")

