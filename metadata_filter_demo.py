
import chromadb
from sentence_transformers import SentenceTransformer

# 1. 加载 Embedding 模型
model = SentenceTransformer("BAAI/bge-small-zh-v1.5")

# 2. 连接现有 ChromaDB
client = chromadb.PersistentClient(path="./bge_chroma_db")

collection = client.get_collection(
    name="lcj_bge_knowledge"
)

# 3. 定义知识元数据
metadata_map = {
    "BUG-001": {
        "module": "积分商城",
        "type": "购物车",
        "severity": "高"
    },
    "BUG-002": {
        "module": "直播日历",
        "type": "数据显示",
        "severity": "高"
    },
    "BUG-003": {
        "module": "用户系统",
        "type": "登录",
        "severity": "中"
    },
    "BUG-004": {
        "module": "直播日历",
        "type": "接口异常",
        "severity": "中"
    },
    "BUG-005": {
        "module": "直播日历",
        "type": "数据同步",
        "severity": "中"
    },
    "BUG-006": {
        "module": "其他",
        "type": "其他",
        "severity": "低"
    }
}

# 4. 给现有知识更新 Metadata
for bug_id, metadata in metadata_map.items():

    result = collection.get(
        ids=[bug_id],
        include=["documents"]
    )

    if not result["ids"]:
        print(f"未找到知识：{bug_id}")
        continue

    collection.update(
        ids=[bug_id],
        metadatas=[metadata]
    )

print("Metadata 更新完成！")

# 5. 用户问题
question = "积分商城提示购物车为空，无法结算"

# 6. 生成问题向量
query_embedding = model.encode(question).tolist()

# 7. 普通向量检索
normal_results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)

# 8. Metadata 过滤检索
filtered_results = collection.query(
    query_embeddings=[query_embedding],
    n_results=6,
    where={
        "$or": [
            {"module": "积分商城"},
            {"module": "直播日历"}
        ]
    }
)

# 9. 输出对比
print("\n========== 普通检索 ==========")

for bug_id, document in zip(
    normal_results["ids"][0],
    normal_results["documents"][0]
):
    print(bug_id, document)

print("\n========== Metadata 过滤检索 ==========")

for bug_id, document in zip(
    filtered_results["ids"][0],
    filtered_results["documents"][0]
):
    print(bug_id, document)
