
import json
from pathlib import Path

from answer_relevancy_demo import evaluate_answer_relevancy
from faithfulness_demo import evaluate_faithfulness




# 2. 计算平均绝对误差 MAE
def calculate_mae(human_scores, model_scores):

    if len(human_scores) != len(model_scores):
        raise ValueError("人工评分和模型评分数量不一致")

    if not human_scores:
        raise ValueError("评估数据集不能为空")

    total_error = 0

    for human_score, model_score in zip(human_scores, model_scores):
        total_error += abs(human_score - model_score)

    return total_error / len(human_scores)

# 3. 计算 Precision、Recall、F1 和混淆矩阵
def calculate_classification_metrics(model_results, human_results):

    if len(model_results) != len(human_results):
        raise ValueError("模型判断和人工判断数量不一致")

    if not model_results:
        raise ValueError("评估数据集不能为空")

    # 以 True（通过）作为正类
    tp = 0
    fp = 0
    fn = 0
    tn = 0

    for model, human in zip(model_results, human_results):

        if model is True and human is True:
            tp += 1

        elif model is True and human is False:
            fp += 1

        elif model is False and human is True:
            fn += 1

        else:
            tn += 1

    # Precision：精确率
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0

    # Recall：召回率
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    # F1：精确率和召回率的调和平均数
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

# 回归检测：比较旧版本和新版本的评估结果
def detect_regression(baseline_results, current_results):

    regression_cases = []
    improved_cases = []
    stable_pass_cases = []
    unresolved_cases = []

    # 遍历旧版本的所有案例
    for case_id, old_result in baseline_results.items():

        # 检查新版本是否包含这个案例
        if case_id not in current_results:
            print(f"警告：新版本缺少案例 {case_id}")
            continue

        new_result = current_results[case_id]

        # 旧版本通过，新版本不通过
        if old_result is True and new_result is False:
            regression_cases.append(case_id)

        # 旧版本不通过，新版本通过
        elif old_result is False and new_result is True:
            improved_cases.append(case_id)

        # 新旧版本都通过
        elif old_result is True and new_result is True:
            stable_pass_cases.append(case_id)

        # 新旧版本都不通过
        else:
            unresolved_cases.append(case_id)

    return {
        "regression_cases": regression_cases,
        "improved_cases": improved_cases,
        "stable_pass_cases": stable_pass_cases,
        "unresolved_cases": unresolved_cases
    }

def detect_metric_regression(baseline_metrics, current_metrics):
    """
    分层评分回归检测：
    比较旧版本和当前版本的各项评估分数。
    """

    metric_names = set(baseline_metrics) | set(current_metrics)

    for metric_name in sorted(metric_names):
        print(f"\n========== {metric_name} 分数回归检测 ==========")

        old_scores = baseline_metrics.get(metric_name, {})
        new_scores = current_metrics.get(metric_name, {})

        regression_cases = []
        improved_cases = []
        stable_cases = []

        for case_id, old_score in old_scores.items():

            if case_id not in new_scores:
                print(f"警告：当前版本缺少 {case_id}")
                continue

            new_score = new_scores[case_id]
            difference = new_score - old_score

            if difference < 0:
                regression_cases.append({
                    "case_id": case_id,
                    "old_score": old_score,
                    "new_score": new_score,
                    "difference": difference
                })

            elif difference > 0:
                improved_cases.append({
                    "case_id": case_id,
                    "old_score": old_score,
                    "new_score": new_score,
                    "difference": difference
                })

            else:
                stable_cases.append(case_id)

        print("评分下降（回归风险）：", regression_cases)
        print("评分提升（能力改善）：", improved_cases)
        print("评分不变（保持稳定）：", stable_cases)

    print("\n========== 分层评分回归检测结束 ==========")
def detect_unsupported_regression(
    baseline_counts,
    current_counts
):
    regression_cases = []
    improved_cases = []
    stable_cases = []

    # 遍历基线中的每个测试案例
    for case_id, old_count in baseline_counts.items():

        # 检查当前版本是否包含这个案例
        if case_id not in current_counts:
            print(f"警告：当前版本缺少案例 {case_id}")
            continue

        new_count = current_counts[case_id]

        difference = new_count - old_count

        # 无依据结论数量增加：回归风险
        if difference > 0:
            regression_cases.append({
                "case_id": case_id,
                "old_count": old_count,
                "new_count": new_count,
                "difference": difference
            })

        # 无依据结论数量减少：能力改善
        elif difference < 0:
            improved_cases.append({
                "case_id": case_id,
                "old_count": old_count,
                "new_count": new_count,
                "difference": difference
            })

        # 数量不变：保持稳定
        else:
            stable_cases.append(case_id)

    print("\n========== Unsupported Claims 回归检测 ==========")

    print("回归风险：", regression_cases)
    print("能力改善：", improved_cases)
    print("保持稳定：", stable_cases)

    print("回归风险案例数量：", len(regression_cases))
    print("改善案例数量：", len(improved_cases))

    return {
        "regression_cases": regression_cases,
        "improved_cases": improved_cases,
        "stable_cases": stable_cases
    }
    # 主函数：统一管理整个 RAG 评估流程
def main():

    # 1. 读取评估数据集
    dataset_path = Path(__file__).with_name("evaluation_dataset.json")

    with open(dataset_path, "r", encoding="utf-8") as file:
        dataset = json.load(file)
    # 3. 保存评估结果
    relevancy_human_scores = []
    relevancy_model_scores = []

    faithfulness_human_scores = []
    faithfulness_model_scores = []

    # 记录每条答案是否存在缺乏证据支持的结论
    faithfulness_no_unsupported_results = []

    # 记录答案相关性评估是否通过
    relevancy_pass_results = []

    model_pass_results = []
    human_pass_results = []
    # 记录当前版本的分层评估分数
    current_metrics = {
        "answer_relevancy": {},
        "faithfulness": {}
    }
    # 记录每个测试案例的无依据结论数量
    current_unsupported_counts = {}
    # 4. 批量执行评估
    print("\n========== RAG Evaluation Dataset 批量评估开始 ==========")
    print("评估案例数量：", len(dataset))


    for case in dataset:

        print("\n" + "=" * 55)
        print(case["id"], "-", case["name"])
        print("=" * 55)

        question = case["question"]
        context = case["context"]
        answer = case["answer"]

        human_scores = case["human_scores"]

        # 第一项：答案相关性
        print("\n正在评估 Answer Relevancy...")

        relevancy_result = evaluate_answer_relevancy(
            question,
            answer
        )

        # 第二项：忠实度
        print("正在评估 Faithfulness...")

        faithfulness_result = evaluate_faithfulness(
            question,
            context,
            answer
        )

        # 读取模型评分
        relevancy_score = relevancy_result["score"]
        faithfulness_score = faithfulness_result["score"]
        # 统计当前案例的无依据结论数量
        unsupported_count = len(
        faithfulness_result["unsupported_claims"]
    )

    # 按案例 ID 保存
        current_unsupported_counts[case["id"]] = unsupported_count
        # 按 CASE ID 保存两个评估指标
        current_metrics["answer_relevancy"][case["id"]] = relevancy_score

        current_metrics["faithfulness"][case["id"]] = faithfulness_score
        

        # 记录人工评分和模型评分
        relevancy_human_scores.append(
            human_scores["answer_relevancy"]
        )
        relevancy_model_scores.append(relevancy_score)

        faithfulness_human_scores.append(
            human_scores["faithfulness"]
        )
        faithfulness_model_scores.append(faithfulness_score)
        # 记录是否不存在缺乏证据支持的结论
        faithfulness_no_unsupported_results.append(
        len(faithfulness_result["unsupported_claims"]) == 0
    )

    # 记录答案相关性是否通过
        relevancy_pass_results.append(
        relevancy_result["is_relevant"]
    )

        # 联合判断：两个评估器都必须通过
        final_pass = (
            relevancy_result["is_relevant"]
            and faithfulness_result["is_faithful"]
        )

        model_pass_results.append(final_pass)
        human_pass_results.append(case["human_expected_pass"])

        # 输出单题结果
        print("\n---------- 评估结果 ----------")

        print(
            "Answer Relevancy：",
            relevancy_score,
            "/ 5"
        )

        print(
            "Faithfulness：",
            faithfulness_score,
            "/ 5"
        )

        print(
            "缺乏证据支持的结论：",
            faithfulness_result["unsupported_claims"]
        )

        print(
            "模型最终判断：",
            "通过" if final_pass else "不通过"
        )

        print(
            "人工预期判断：",
            "通过" if case["human_expected_pass"] else "不通过"
        )


    # 5. 计算两个评估器的 MAE
    relevancy_mae = calculate_mae(
        relevancy_human_scores,
        relevancy_model_scores
    )

    faithfulness_mae = calculate_mae(
        faithfulness_human_scores,
        faithfulness_model_scores
    )


    # 6. 计算最终判断准确率
    correct_count = sum(
        model_result == human_result
        for model_result, human_result
        in zip(model_pass_results, human_pass_results)
    )

    pass_accuracy = correct_count / len(dataset)

    # 7. 计算 Precision、Recall、F1
    classification_metrics = calculate_classification_metrics(
        model_pass_results,
        human_pass_results
    )


    # 7. 输出汇总结果
    print("\n" + "=" * 55)
    print("========== 评估数据集汇总 ==========")

    print("\n【Answer Relevancy】")
    print("人工评分：", relevancy_human_scores)
    print("模型评分：", relevancy_model_scores)
    print("MAE：", round(relevancy_mae, 2))

    print("\n【Faithfulness】")
    print("人工评分：", faithfulness_human_scores)
    print("模型评分：", faithfulness_model_scores)
    print("MAE：", round(faithfulness_mae, 2))

    print("\n【联合评估】")
    print("模型判断：", model_pass_results)
    print("人工预期：", human_pass_results)

    print("判断正确数量：", correct_count)
    print("测试案例数量：", len(dataset))
    print("最终判断准确率：", round(pass_accuracy * 100, 2), "%")

    # 输出混淆矩阵
    print("\n【混淆矩阵】")
    print("TP（真正例）：", classification_metrics["TP"])
    print("FP（假正例）：", classification_metrics["FP"])
    print("FN（假负例）：", classification_metrics["FN"])
    print("TN（真负例）：", classification_metrics["TN"])

    # 输出分类评估指标
    print("\n【分类评估指标】")
    print(
        "Precision（精确率）：",
        round(classification_metrics["precision"] * 100, 2),
        "%"
    )

    print(
        "Recall（召回率）：",
        round(classification_metrics["recall"] * 100, 2),
        "%"
    )

    print(
        "F1 Score（F1分数）：",
        round(classification_metrics["f1"] * 100, 2),
        "%"
    )


    # 8. Threshold Calibration（阈值校准）实验

    print("\n========== Faithfulness 阈值对比实验 ==========")

    for threshold in [4, 3]:

        # 三个条件必须同时满足：
        # 1. 答案相关性通过
        # 2. Faithfulness 评分达到当前阈值
        # 3. 不存在缺乏证据支持的结论

        threshold_model_results = [
            relevancy_pass
            and faithfulness_score >= threshold
            and no_unsupported
            for relevancy_pass, faithfulness_score, no_unsupported
            in zip(
                relevancy_pass_results,
                faithfulness_model_scores,
                faithfulness_no_unsupported_results
            )
        ]

        # 计算当前阈值下的分类指标
        threshold_metrics = calculate_classification_metrics(
            threshold_model_results,
            human_pass_results
        )

        print("\nFaithfulness 通过阈值：", threshold)

        print("模型判断：", threshold_model_results)

        print("TP：", threshold_metrics["TP"])
        print("FP：", threshold_metrics["FP"])
        print("FN：", threshold_metrics["FN"])
        print("TN：", threshold_metrics["TN"])

        print(
            "Precision：",
            round(threshold_metrics["precision"] * 100, 2),
            "%"
        )

        print(
            "Recall：",
            round(threshold_metrics["recall"] * 100, 2),
            "%"
        )

        print(
            "F1 Score：",
            round(threshold_metrics["f1"] * 100, 2),
            "%"
        )

    print("\n========== 批量评估结束 ==========")
    print("\n========== Unsupported Claims 统计 ==========")

    for case_id, count in current_unsupported_counts.items():
        print(f"{case_id}：{count} 条无依据结论")

    # 9. Regression Test（回归测试）

    print("\n========== Regression Test 回归测试 ==========")

    # 读取历史基线
    baseline_path = Path(__file__).with_name("regression_baseline.json")

    with open(baseline_path, "r", encoding="utf-8") as file:
        baseline_data = json.load(file)

    baseline_results = baseline_data["results"]
    baseline_metrics = baseline_data["metrics"]
    # 将本次评估结果转换为 CASE ID 对应的字典
    current_results = {
        case["id"]: result
        for case, result in zip(dataset, model_pass_results)
    }

    # 执行回归检测
    regression_result = detect_regression(
        baseline_results,
        current_results
    )

    # 执行分层评分回归检测
    detect_metric_regression(
        baseline_metrics,
        current_metrics
    )
    print("\n基线版本：", baseline_data["version"])

    print("\n【回归风险】")
    print(regression_result["regression_cases"])

    print("\n【能力改善】")
    print(regression_result["improved_cases"])

    print("\n【保持通过】")
    print(regression_result["stable_pass_cases"])

    print("\n【仍未解决】")
    print(regression_result["unresolved_cases"])

    print("\n回归案例数量：", len(regression_result["regression_cases"]))
    print("改善案例数量：", len(regression_result["improved_cases"]))

    if regression_result["regression_cases"]:
        print("\n检测到回归风险，请检查相关案例！")
    else:
        print("\n没有检测到回归风险！")



    baseline_unsupported_counts = (
        baseline_data["unsupported_claims"]["counts"]
    )

    # 执行无依据结论回归检测
    detect_unsupported_regression(
        baseline_unsupported_counts,
        current_unsupported_counts
    )
# 程序入口：直接运行本文件时，启动 main()
if __name__ == "__main__":
    main()