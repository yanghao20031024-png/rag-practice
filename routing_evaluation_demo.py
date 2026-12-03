
import os
import json
from dotenv import load_dotenv
from openai import OpenAI


# =====================================
# 1. 加载 API
# =====================================

load_dotenv()

api_key = os.getenv("DEEPSEEK_API_KEY")

if not api_key:
    raise ValueError("没有读取到 DEEPSEEK_API_KEY")

client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com"
)

MODEL_NAME = "deepseek-flash"


# =====================================
# 2. 业务模块白名单
# =====================================

ALLOWED_MODULES = [
    "积分商城",
    "直播日历",
    "用户系统",
    "其他"
]


# =====================================
# 3. 测试数据
# =====================================

TEST_CASES = [
    {
        "question": "购物车为空，无法完成结算",
        "expected": ["积分商城"]
    },
    {
        "question": "积分兑换商品失败",
        "expected": ["积分商城"]
    },
    {
        "question": "直播结束后日历没有显示当天的数据",
        "expected": ["直播日历"]
    },
    {
        "question": "直播数据接口发生超时",
        "expected": ["直播日历"]
    },
    {
        "question": "用户登录时提示账号或密码错误",
        "expected": ["用户系统"]
    },
    {
        "question": "用户账号无法正常登录",
        "expected": ["用户系统"]
    },
    {
        "question": "登录异常，同时直播日历没有显示当天数据",
        "expected": ["用户系统", "直播日历"]
    },
    {
        "question": "后台页面展示颜色无法修改",
        "expected": ["其他"]
    },
    {
        "question": "购物车里面明明有商品，但是点结算说是空的。",
        "expected": ["积分商城"]
    },
    {
        "question": "昨天直播完了，今天日历还是空白。",
        "expected": ["直播日历"]
    },
    {
        "question": "账号进不去，另外直播记录也没更新。",
        "expected": ["用户系统", "直播日历"]
    },
    {
        "question": "系统有点问题，昨天的数据看不到。",
        "expected": []
    },
    {
        "question": "积分兑换成功了，但是直播日历没有更新当天记录。",
        "expected": ["积分商城", "直播日历"]
    }
]


# =====================================
# 4. LLM 路由函数
# =====================================

def route_metadata(question):

    system_prompt = """
你是企业系统问题分类助手。

必须根据以下企业业务分类体系进行判断：

1. 积分商城：
积分兑换、商品兑换、购物车、购物车为空、
商品结算、积分购买等问题。

2. 直播日历：
直播记录、日历展示、直播数据同步、
直播结束后数据不显示、直播数据接口异常等问题。

3. 用户系统：
用户登录、账号、密码、用户身份、
用户账户异常等问题。

4. 其他：
不属于以上三个模块的问题。

判断规则：
- 必须理解企业内部业务含义。
- 不要仅根据关键词判断。
- 一个问题可以涉及多个模块。
- 多模块问题必须全部识别。
- 不确定具体模块时，返回空数组。
- 不允许输出白名单以外的模块。

只输出 JSON，不要输出其他内容。

格式：
{
    "modules": ["积分商城"],
    "reason": "判断理由"
}
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ],
        response_format={"type": "json_object"},
        temperature=0
    )

    content = response.choices[0].message.content

    result = json.loads(content)

    modules = result.get("modules", [])

    if not isinstance(modules, list):
        raise ValueError("modules 必须是数组")

    if any(
        not isinstance(module, str)
        or module not in ALLOWED_MODULES
        for module in modules
    ):
        raise ValueError(f"出现非法模块：{modules}")

    modules = list(dict.fromkeys(modules))

    return {
        "modules": modules,
        "reason": result.get("reason", "")
    }


# =====================================
# 5. 执行评估
# =====================================

def run_evaluation():

    total = len(TEST_CASES)

    # 完全匹配统计
    exact_match_count = 0

    # 全局多标签分类统计
    tp = 0
    fp = 0
    fn = 0

    # 每个模块独立统计
    module_stats = {
        module: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
        }
        for module in ALLOWED_MODULES
    }

    # =====================================
    # 逐题测试
    # =====================================

    for index, case in enumerate(TEST_CASES, start=1):

        query = case["question"]
        expected_set = set(case["expected"])

        print(f"\n========== 测试问题 {index} ==========")
        print("用户问题：", query)
        print("标准模块：", sorted(expected_set))

        try:

            result = route_metadata(query)

            actual_set = set(result.get("modules", []))

            reason = result.get("reason", "")

            # 1. 判断是否完全匹配
            is_correct = actual_set == expected_set

            if is_correct:
                exact_match_count += 1

            # 2. 全局 TP、FP、FN
            tp += len(expected_set & actual_set)
            fp += len(actual_set - expected_set)
            fn += len(expected_set - actual_set)

            # 3. 按模块统计 TP、FP、FN
            for module in ALLOWED_MODULES:

                if module in expected_set and module in actual_set:

                    module_stats[module]["tp"] += 1

                elif module not in expected_set and module in actual_set:

                    module_stats[module]["fp"] += 1

                elif module in expected_set and module not in actual_set:

                    module_stats[module]["fn"] += 1
                else:
                    module_stats[module]["tn"] += 1

            print("实际模块：", sorted(actual_set))
            print("判断理由：", reason)
            print("测试结果：", "正确" if is_correct else "错误")

        except Exception as e:

            # 模型调用失败：预测为空
            # 标准答案中的模块全部算作 FN

            fn += len(expected_set)

            for module in expected_set:
                module_stats[module]["fn"] += 1

            print("实际模块：调用失败")
            print("错误信息：", str(e))
            print("测试结果：错误")

    # =====================================
    # 6. 计算全局评估指标
    # =====================================

    accuracy = (
        exact_match_count / total
        if total
        else 0.0
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp)
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn)
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )

    # =====================================
    # 7. 计算每个模块的 F1
    # =====================================

    module_f1_scores = {}

    for module, stats in module_stats.items():

        module_tp = stats["tp"]
        module_fp = stats["fp"]
        module_fn = stats["fn"]

        denominator = (
            2 * module_tp
            + module_fp
            + module_fn
        )

        # 没有正向统计记录的模块不参与 Macro F1
        if denominator == 0:
            continue

        module_f1 = (
            2 * module_tp / denominator
        )

        module_f1_scores[module] = module_f1

    # =====================================
    # 8. 计算 Macro F1
    # =====================================

    macro_f1 = (
        sum(module_f1_scores.values())
        / len(module_f1_scores)
        if module_f1_scores
        else 0.0
    )

    # =====================================
    # 9. 输出最终评估报告
    # =====================================

    print("\n========== 路由评估汇总 ==========")

    print("测试总数：", total)
    print("完全匹配数量：", exact_match_count)
    print("错误数量：", total - exact_match_count)

    print(f"完全匹配准确率：{accuracy:.2%}")

    print("\n---------- 多标签整体评估 ----------")

    print("总 TP：", tp)
    print("总 FP：", fp)
    print("总 FN：", fn)

    print(f"Micro Precision（微平均精确率）：{precision:.2%}")
    print(f"Micro Recall（微平均召回率）：{recall:.2%}")
    print(f"Micro F1 Score（微平均 F1 分数）：{f1:.2%}")

    print("\n---------- 各模块评估 ----------")

    for module, stats in module_stats.items():

     tp_module = stats["tp"]
     fp_module = stats["fp"]
     fn_module = stats["fn"]
     tn_module = stats["tn"]

     print(f"\n模块：{module}")

     print(f"TP（真阳性）：{tp_module}")
     print(f"FP（假阳性）：{fp_module}")
     print(f"FN（假阴性）：{fn_module}")
     print(f"TN（真阴性）：{tn_module}")

     print("混淆矩阵：")
     print("                 模型预测")
     print("              有该模块  无该模块")
     print(f"标准答案 有       {tp_module:>3}       {fn_module:>3}")
     print(f"标准答案 无       {fp_module:>3}       {tn_module:>3}")

     if module in module_f1_scores:
        print(f"F1 Score：{module_f1_scores[module]:.2%}")
     else:
        print("无有效统计数据，不参与 Macro F1")

     print(f"样本总数：{tp_module + fp_module + fn_module + tn_module}")

    print("\n---------- 宏平均评估 ----------")

    print(
        f"Macro F1 Score（宏平均 F1 分数）："
        f"{macro_f1:.2%}"
    )


# =====================================
# 10. 程序入口
# =====================================

if __name__ == "__main__":
    run_evaluation()
