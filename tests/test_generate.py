"""generate() 空结果守卫的最小测试。

跑法（在仓库根目录）：
    pytest tests/test_generate.py -v

两个用例都不需要联网、不需要真实模型、不需要 .env：
- 空结果：守卫直接返回固定回复。测试里把 _get_client 换成一个
  "一碰就报错"的假函数，所以只要守卫失效、多调了一次模型，
  测试就会立刻报错——这正是要验证的。
- 有结果：用假客户端替换 _get_client，让 generate() 走完正常流程，
  证明守卫只拦空结果，不影响正常回答。
"""

import rag.generate as gen


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeResponse:
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]


class _FakeCompletions:
    """假装是 OpenAI 客户端的 completions，只记自己有没有被调过。"""

    def __init__(self, content):
        self._content = content
        self.called = False

    def create(self, **kwargs):
        self.called = True
        return _FakeResponse(self._content)


class _FakeChat:
    def __init__(self, content):
        self.completions = _FakeCompletions(content)


class _FakeClient:
    def __init__(self, content):
        self.chat = _FakeChat(content)


def test_empty_results_returns_fixed_reply_without_calling_llm(monkeypatch):
    """results 为空：直接回固定回复，且绝不能调大模型。"""

    def _boom():
        raise AssertionError("守卫失效：空结果时调用了大模型客户端")

    monkeypatch.setattr(gen, "_get_client", _boom)

    output = gen.generate("今天中午吃什么", [])

    assert output["answer"] == gen.EMPTY_ANSWER
    assert output["cited_ids"] == []
    assert output["context"] == ""
    assert output["status"] == "insufficient"
    assert "未调用大模型" in output["reason"]


def test_results_present_calls_llm_and_extracts_citations(monkeypatch):
    """有结果：正常走模型，引用能从答案里还原成 doc_id。"""
    fake = _FakeClient("结论是订单提交失败[1]，请按步骤处理[2]。")
    monkeypatch.setattr(gen, "_get_client", lambda: fake)

    results = [
        {"doc_id": "MANUAL#2", "text": "故障三：订单提交失败……"},
        {"doc_id": "MANUAL#3", "text": "故障四：上传图片超出大小……"},
    ]
    output = gen.generate("订单提交失败怎么办", results)

    assert fake.chat.completions.called is True
    assert output["status"] == "ok"
    assert output["cited_ids"] == ["MANUAL#2", "MANUAL#3"]
    assert "[1]" in output["context"] and "[2]" in output["context"]
