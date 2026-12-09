"""对比两种切法：按字数切 vs 按标题切。"""

from pathlib import Path

from rag.chunking import split, split_by_heading

text = Path("corpus/manual.md").read_text(encoding="utf-8")
print(f"原文长度：{len(text)} 字符\n")

by_size = split(text)
by_heading = split_by_heading(text)

print(f"按字数切 → {len(by_size)} 块")
print(f"按标题切 → {len(by_heading)} 块\n")

print("=" * 60)
print("按字数切：每块的开头 40 字")
print("=" * 60)
for i, chunk in enumerate(by_size, start=1):
    head = chunk.replace("\n", " ")[:40]
    print(f"  {i}. [{len(chunk):3d}字] {head}")

print()
print("=" * 60)
print("按标题切：每块的开头 40 字")
print("=" * 60)
for i, chunk in enumerate(by_heading, start=1):
    head = chunk.replace("\n", " ")[:40]
    print(f"  {i}. [{len(chunk):3d}字] {head}")
