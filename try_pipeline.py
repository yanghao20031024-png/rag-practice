"""验证完整 pipeline：一个能答的问题 + 一个不能答的问题。"""

from rag.pipeline import build_index, run

RAW_DOCS = [
    {"doc_id": "BUG-001", "text": "积分兑换商品时提示购物车为空，无法完成结算。"},
    {"doc_id": "BUG-002", "text": "直播结束后，日历中没有显示当天的直播数据。"},
    {"doc_id": "BUG-003", "text": "用户登录时提示账号或密码错误，无法正常进入系统。"},
    {"doc_id": "BUG-004", "text": "直播数据接口发生超时，可能导致页面无法正常显示直播数据。"},
    {"doc_id": "BUG-005", "text": "直播结束后，系统需要通过数据同步任务更新直播记录。"},
    {"doc_id": "BUG-006", "text": "后台支持修改日历页面的展示颜色和字体。"},
]

print("正在建索引...")
index = build_index(RAW_DOCS)
print(f"知识库共 {len(index)} 条\n")

for query in ["直播结束后日历没有显示当天的数据", "今天中午吃什么"]:
    print("=" * 55)
    print("问题：", query)
    print("=" * 55)

    result = run(query, index)

    print("状态：", result["status"])
    print("提示：", result["message"])
    print("证据：")
    for rank, item in enumerate(result["results"], start=1):
        print(f"  {rank}. {item['score']:8.3f}  {item['doc_id']}  {item['text']}")
    print()
