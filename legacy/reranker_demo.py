
from FlagEmbedding import FlagReranker

# 1. 加载中文 Reranker 模型
reranker = FlagReranker(
    "BAAI/bge-reranker-base",
    use_fp16=False
)

# 2. 用户问题
query = "LCJ 日历跨天后，直播数据为什么不显示？"

# 3. 从知识库召回的候选文档
documents = [
    "LCJ 日历跨天后，需要检查日期范围和直播数据同步状态。",
    "直播数据接口发生超时，可能导致页面无法正常显示直播数据。",
    "LCJ 后台支持修改日历页面的展示颜色和字体。",
    "直播结束后，系统需要通过数据同步任务更新直播记录。"
]

# 4. 组合问题与候选文档
sentence_pairs = [
    [query, document]
    for document in documents
]

# 5. 使用 Reranker 计算相关性分数
scores = reranker.compute_score(sentence_pairs)

# 6. 按分数从高到低排序
results = sorted(
    zip(documents, scores),
    key=lambda item: item[1],
    reverse=True
)

# 7. 输出结果
print("\n===== Reranker 排序结果 =====")

for rank, (document, score) in enumerate(results, start=1):
    print(f"\n排名：{rank}")
    print(f"相关性分数：{score:.4f}")
    print(f"文档内容：{document}")
