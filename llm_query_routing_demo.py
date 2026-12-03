
import os
import json
from dotenv import load_dotenv
from openai import OpenAI

# 1. 读取 API Key
load_dotenv()
api_key = os.getenv("DEEPSEEK_API_KEY")

if not api_key:
    raise ValueError("没有读取到 DEEPSEEK_API_KEY")

# 2. 创建 DeepSeek 客户端
client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com"
)

# 3. 允许模型选择的模块（白名单）
ALLOWED_MODULES = [
    "积分商城",
    "直播日历",
    "用户系统",
    "其他"
]


def llm_route(query):
    # 4. 让大模型判断问题涉及哪些模块
    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {
                "role": "system",
                "content": """
你是企业系统问题分类助手。

请判断用户问题涉及哪些业务模块。
可选模块只有：
积分商城、直播日历、用户系统、其他。

一个问题可以涉及多个模块。
必须根据问题含义判断，不要只依赖关键词。

请严格按照 JSON 格式输出：
{
    "modules": ["模块名称"],
    "reason": "判断理由"
}

如果无法判断具体模块，modules 输出空数组。
不要输出 JSON 以外的内容。
"""
            },
            {
                "role": "user",
                "content": query
            }
        ],
        response_format={"type": "json_object"},
        stream=False
    )

    # 5. 获取模型返回的 JSON 文本
    content = response.choices[0].message.content

    if not content:
        raise ValueError("模型没有返回有效内容")

    result = json.loads(content)

    # 6. 校验模型返回的数据
    modules = result.get("modules", [])

    if not isinstance(modules, list):
        raise ValueError("modules 必须是列表")

    invalid_modules = [
        module for module in modules
        if module not in ALLOWED_MODULES
    ]

    if invalid_modules:
        raise ValueError(f"模型返回了不允许的模块：{invalid_modules}")

    # 去重，避免同一个模块重复出现
    modules = list(dict.fromkeys(modules))

    # 7. Python 根据模块生成检索过滤条件
    if not modules:
        query_filter = None

    elif len(modules) == 1:
        query_filter = {"module": modules[0]}

    else:
        query_filter = {
            "$or": [
                {"module": module}
                for module in modules
            ]
        }

    return {
        "modules": modules,
        "reason": result.get("reason", ""),
        "query_filter": query_filter
    }


# 8. 测试三个问题
test_questions = [
    "购物车结算失败，提示购物车为空。",
    "直播结束后，日历没有显示当天的数据。",
   "用户登录时提示账号异常，同时直播日历也没有显示昨天的数据。"
]

for question in test_questions:
    print("\n========== 路由测试 ==========")
    print("用户问题：", question)

    result = llm_route(question)

    print("识别模块：", result["modules"])
    print("判断理由：", result["reason"])
    print("检索过滤条件：", result["query_filter"])

    if result["query_filter"] is None:
        print("检索策略：无法确定模块，使用全库检索")
    else:
        print("检索策略：按照识别出的模块进行过滤")
