
from sentence_transformers import SentenceTransformer

# 1. 加载中文 Embedding 模型
print("正在加载 Embedding 模型...")

model = SentenceTransformer("BAAI/bge-small-zh-v1.5")

# 2. 准备三条 LCJ 业务文本
documents = [
    "积分兑换时，系统提示购物车为空，无法完成结算。",
    "用户账户积分不足，无法完成商品兑换。",
    "主播直播结束后，直播数据没有同步。"
]

# 3. 将文本转换为向量
vectors = model.encode(documents)

# 4. 查看结果
print("\n===== Embedding 结果 =====")

for index, vector in enumerate(vectors, start=1):
    print(f"\n文本 {index}：{documents[index - 1]}")
    print(f"向量维度：{len(vector)}")
    print(f"向量前 5 个数字：{vector[:5]}")
