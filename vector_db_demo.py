
import chromadb

# 1. 连接本地持久化数据库
client = chromadb.PersistentClient(path="./chroma_db")

# 2. 获取知识集合
collection = client.get_or_create_collection(
    name="lcj_knowledge"
)

# 3. 将模拟故障知识写入数据库
# 使用 upsert，重复运行时会更新相同 ID，不会因为 ID 重复报错
collection.upsert(
    ids=["BUG-001", "BUG-002", "BUG-003"],
    documents=[
        "积分兑换商品时提示购物车为空，无法完成结算。",
        "直播结束后，日历中没有显示当天的直播数据。",
        "用户登录时提示账号或密码错误，无法正常进入系统。"
    ],
    metadatas=[
        {"category": "积分系统"},
        {"category": "直播系统"},
        {"category": "用户系统"}
    ]
)

print("知识库记录数量：", collection.count())

# 4. 输入用户问题
question = "为什么我使用积分购买商品时，系统提示购物车为空？"

# 5. 执行语义检索，返回最相关的两条知识
results = collection.query(
    query_texts=[question],
    n_results=2
)

# 6. 输出检索结果
print("\n用户问题：", question)
print("\n检索结果：")

for i, doc in enumerate(results["documents"][0]):
    print(f"\n第 {i + 1} 条：")
    print("ID：", results["ids"][0][i])
    print("知识：", doc)
    print("分类：", results["metadatas"][0][i])
    print("距离：", results["distances"][0][i])

