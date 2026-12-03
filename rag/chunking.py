
"""把长文档切成可检索的小块。"""
"""把长文档切成可检索的小块。"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_CHUNK_SIZE = 300
DEFAULT_CHUNK_OVERLAP = 100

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