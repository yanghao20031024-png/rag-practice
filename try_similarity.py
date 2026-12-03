"""观察语义相似度：意思越近，两个向量的点积越大。"""

from rag.embedding import encode_one


def dot(a, b):
    """两个向量的点积。因为向量已归一化，点积就等于余弦相似度。"""
    return sum(x * y for x, y in zip(a, b))


a = encode_one("购物车为空，无法结算")
b = encode_one("结算时提示购物车为空")
c = encode_one("直播结束后日历没有数据")
d = encode_one("今天中午吃什么")

print("a·b =", round(dot(a, b), 3))
print("a·c =", round(dot(a, c), 3))
print("a·d =", round(dot(a, d), 3))
