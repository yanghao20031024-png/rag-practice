"""把长文档切成可检索的小块。

两种切法：
- split()            按字数切（不知道文档结构）
- split_by_heading() 按标题切（利用文档结构，并把标题拼进正文）
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_CHUNK_SIZE = 300
DEFAULT_CHUNK_OVERLAP = 100

# 太短的块没有检索价值（比如只剩一个文档标题），直接丢掉
MIN_BLOCK_CHARS = 20

SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]


def split(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """把文本切成块。

    返回：["块1", "块2", ...]
    """
    if not text or not text.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
    )
    return splitter.split_text(text)


def split_by_heading(text: str, level: int = 2) -> list[str]:
    """按标题切块，并把标题拼进每块的正文。

    为什么要把标题拼进去：
    单独一块"处理方案：1. 检查订单请求记录……"看不出是哪条故障。
    拼上"故障三：订单提交失败"之后，这块才带有"它在说什么"的信息，
    检索时才能跟用户的问题对上。

    level=2 表示按 "## " 切（一级标题 "# " 视为文档标题，不切）。
    """
    if not text or not text.strip():
        return []

    marker = "#" * level + " "
    blocks: list[str] = []
    title = ""
    body: list[str] = []

    for line in text.splitlines():
        if line.startswith(marker):
            blocks.append(_render(title, body))
            title = line[len(marker):].strip()
            body = []
        else:
            body.append(line)

    blocks.append(_render(title, body))

    # 丢掉太短的块：文档标题这类没有正文内容的块，参与检索只会占名额
    return [block for block in blocks if len(block) >= MIN_BLOCK_CHARS]


def _render(title: str, body: list[str]) -> str:
    """把标题和正文拼成一块。"""
    content = "\n".join(body).strip()

    if not title:
        return content

    return f"{title}\n\n{content}".strip()


# 手册里固定的小节名。识别它们需要"知道文档骨架"——
# 这正是结构感知切块和按字数切块最本质的区别。
SECTION_LABELS = ("故障现象", "可能原因", "处理方案", "验证方式")


def split_by_section(text: str, level: int = 2) -> list[str]:
    """按小节切块：故障标题 + 小节名一起拼进正文。

    粒度比 split_by_heading 更细：
    - 按标题切：一条故障一块（约 200 字）
    - 按小节切：一条故障拆成 4 块（每块约 50 字）

    块越细，检索越准（噪声少），但上下文越少（模型可能不知道这块在讲什么）。
    所以每块都把"故障X：标题 / 小节名"挂在前面当上下文。
    """
    if not text or not text.strip():
        return []

    marker = "#" * level + " "
    blocks: list[str] = []

    fault = ""
    section = ""
    body: list[str] = []

    def flush() -> None:
        content = "\n".join(body).strip()
        if not content:
            body.clear()
            return

        head = f"{fault} / {section}".strip(" /")
        block = f"{head}\n\n{content}".strip()

        if len(block) >= MIN_BLOCK_CHARS:
            blocks.append(block)

        body.clear()

    for line in text.splitlines():
        stripped = line.strip()

        # 新的故障标题
        if stripped.startswith(marker):
            flush()
            fault = stripped[len(marker):].strip()
            section = ""
            continue

        # 新的小节名（"故障现象：" 这种以冒号结尾的短行）
        label = stripped.rstrip("：:").strip()
        if label in SECTION_LABELS:
            flush()
            section = label
            continue

        body.append(line)

    flush()

    return blocks
