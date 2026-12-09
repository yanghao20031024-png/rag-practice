"""验证 gate.is_sufficient：用真实 Reranker 分数试不同阈值。"""

from rag.gate import is_sufficient

# 来自 try_rerank.py 的真实分数
cases = [
    ("真正相关", 5.240),
    ("弱相关（Day1 里那条 1.06 的同类）", 1.060),
    ("同领域噪声", -10.197),
    ("完全无关", -10.196),
]

for threshold in (0.0, 2.0, 5.0):
    print(f"\n阈值 = {threshold}")
    print("-" * 50)
    for name, score in cases:
        results = [{"doc_id": name, "score": score}]
        ok = is_sufficient(results, threshold=threshold)
        print(f"  {'答' if ok else '拒'}   {score:8.3f}   {name}")
