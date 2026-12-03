
import chromadb
from sentence_transformers import SentenceTransformer

# 1. 加载之前使用过的 BGE 模型
model = SentenceTransformer("BAAI/bge-small-zh-v1.5")

# 2. 准备模拟业务知识
documents = [
    "积分兑换商品时提示购物车为空，无法完成结算。",
    "直播结束后，日历中没有显示当天的直播数据。",
    "用户登录时提示账号或密码错误，无法正常进入系统。"
]

ids = ["BUG-001", "BUG-002", "BUG-003"]

# 3. 使用 BGE 生成文档向量
document_embeddings = model.encode(
    documents,
    normalize_embeddings=True
).tolist()

# 4. 创建 ChromaDB 本地数据库
client = chromadb.PersistentClient(
    path="./bge_chroma_db"
)

# 5. 创建集合
# 因为我们自己提供向量，所以不需要 ChromaDB 默认模型
collection = client.get_or_create_collection(
    name="lcj_bge_knowledge",
    metadata={"hnsw:space": "cosine"}
)

# 6. 保存文档、向量和 ID
collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=document_embeddings
)

print("知识入库数量：", collection.count())

# 7. 用户输入问题
question = "积分购买商品时，为什么会提示购物车为空？"

# 8. 使用同一个 BGE 模型生成查询向量
query_embedding = model.encode(
    [question],
    normalize_embeddings=True
).tolist()

# 9. 使用向量进行检索
results = collection.query(
    query_embeddings=query_embedding,
    n_results=2
)

# 10. 输出检索结果
for i, doc in enumerate(results["documents"][0]):
    print("\n检索结果：", doc)
    print("ID：", results["ids"][0][i])
    print("距离：", results["distances"][0][i])
