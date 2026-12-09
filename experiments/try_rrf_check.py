"""验证 rrf_fuse 的确定性：交换输入顺序，输出必须完全一致。"""

from rag.retrieval import rrf_fuse

vector = ["BUG-002", "BUG-005", "BUG-004", "BUG-006"]
bm25 = ["BUG-002", "BUG-004", "BUG-005", "BUG-006"]

a = [x[0] for x in rrf_fuse([vector, bm25])]
b = [x[0] for x in rrf_fuse([bm25, vector])]

print("顺序 A:", a)
print("顺序 B:", b)

assert a == b, "确定性被破坏：交换输入顺序后结果不同"
assert a == ["BUG-002", "BUG-004", "BUG-005", "BUG-006"], f"没复现预期：{a}"

print("通过")