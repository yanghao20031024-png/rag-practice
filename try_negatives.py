"""诊断：手册里没有答案的问题，现在被判定成什么。"""

from pathlib import Path

from rag.chunking import split_by_heading
from rag.gate import DEFAULT_THRESHOLD
from rag.pipeline import build_index, retrieve

NEGATIVES = [
    "直播结束后日历没有显示当天数据",
    "用户登录时提示密码错误",
    "如何导出积分明细报表",
    "打开后台页面很卡",
    "系统早会功能，语音转文字识别不出来",
    "选品中心商品添加不了",
    "用户积分丢失",
]

text = Path("corpus/manual.md").read_text(encoding="utf-8")
index = build_index([{"doc_id": "MANUAL", "text": text}], splitter=split_by_heading)

print(f"阈值 = {DEFAULT_THRESHOLD}\n")

for question in NEGATIVES:
    results = retrieve(question, index, candidate_count=1)
    if not results:
        print(f"  无结果  {question}")
        continue

    best = results[0]
    verdict = "误答 ✗" if best["score"] >= DEFAULT_THRESHOLD else "拒答 ✓"
    head = best["text"].replace("\n", " ")[:28]
    print(f"  {verdict}  {best['score']:7.3f}  {question}")
    print(f"             命中块：{head}")
