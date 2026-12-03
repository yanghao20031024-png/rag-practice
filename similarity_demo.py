
from sentence_transformers import SentenceTransformer, util

# 1. 加载与知识库相同的 Embedding 模型
print("正在加载模型...")
model = SentenceTransformer("BAAI/bge-small-zh-v1.5")

# 2. 模拟知识库中的三条知识
documents = [
    "积分兑换时，系统提示购物车为空，无法完成结算。",
    "用户账户积分不足，无法完成商品兑换。",
    "主播直播结束后，直播数据没有同步。"
]

# 3. 将知识库文本转换为向量
document_vectors = model.encode(
    documents,
    normalize_embeddings=True
)

# 4. 用户提出一个问题
query = "为什么我用积分买商品时，系统一直提示购物车为空？"

# 5. 将用户问题也转换为向量
query_vector = model.encode(
    query,
    normalize_embeddings=True
)

# 6. 计算用户问题与每条知识的相似度
scores = util.cos_sim(query_vector, document_vectors)[0]

# 7. 按相似度从高到低排序
results = sorted(
    enumerate(scores.tolist()),
    key=lambda item: item[1],
    reverse=True
)

# 8. 输出检索结果
print("\n========== 相似度检索结果 ==========")

for rank, (index, score) in enumerate(results, start=1):
    print(f"\n排名：{rank}")
    print(f"相似度：{score:.4f}")
    print(f"知识内容：{documents[index]}")

print("\n========== 检索完成 ==========")
