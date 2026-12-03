
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. 模拟一份 LCJ 故障操作手册
document = """
# LCJ 积分兑换故障处理手册

## 故障一：购物车为空

故障现象：
用户使用积分购买商品时，系统提示购物车为空，无法完成结算。

可能原因：
1. 商品没有成功加入购物车。
2. 商品已经下架或失效。
3. 购物车中的商品不符合积分兑换规则。

处理方案：
1. 检查商品是否成功加入购物车。
2. 检查商品当前是否处于有效状态。
3. 检查商品是否支持积分兑换。
4. 重新进入商品页面尝试兑换。

验证方式：
确认商品成功进入购物车，并且可以正常进入结算页面。

## 故障二：积分不足

故障现象：
用户提交积分兑换订单时，系统提示积分不足。

可能原因：
用户当前账户的可用积分低于商品兑换所需积分。

处理方案：
1. 查询用户当前可用积分。
2. 核对商品所需兑换积分。
3. 确认积分记录是否正常。
4. 满足兑换条件后重新提交订单。

验证方式：
确认账户可用积分满足兑换条件，订单能够正常提交。

## 故障三：订单提交失败

故障现象：
用户点击提交订单后，系统没有成功创建订单。

可能原因：
1. 网络请求超时。
2. 商品状态发生变化。
3. 订单提交接口返回异常。

处理方案：
1. 检查订单请求记录。
2. 检查商品当前状态。
3. 查询接口错误日志。
4. 确认订单是否已经创建，避免重复提交。

验证方式：
通过订单记录确认订单是否成功创建。
"""

# 2. 创建文本切分器
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=100,
    separators=[
        "\n\n",
        "\n",
        "。",
        "！",
        "？",
        "；",
        "，",
        " ",
        ""
    ]
)

# 3. 执行切分
chunks = text_splitter.split_text(document)

# 4. 查看结果
print(f"原始文档长度：{len(document)}")
print(f"生成 Chunk 数量：{len(chunks)}")

for index, chunk in enumerate(chunks, start=1):
    print("\n" + "=" * 50)
    print(f"Chunk {index}")
    print(f"字符长度：{len(chunk)}")
    print("-" * 50)
    print(chunk)
print("\n===== Chunk 长度统计 =====")

for i, chunk in enumerate(chunks, start=1):
    print(f"第 {i} 段：{len(chunk)} 个字符")