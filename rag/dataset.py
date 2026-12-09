"""评估数据集的加载。

为什么放在包里而不是某个脚本里：
之前 load_cases 写在 try_eval.py 中，被另外 3 个脚本 import。
一旦那个脚本改名或移动，整条链就断——而且会形成"脚本依赖脚本"的网状结构。
数据加载属于包的能力，不属于某一次实验。
"""

from pathlib import Path


def load_cases(path: Path) -> list[tuple[str, str, str]]:
    """从 markdown 表格里读评估问题集：返回 [(问题, 故障, 小节), ...]。

    表格格式：| 问题 | 故障 | 小节 |
    跳过表头行和分隔行（|---|---|---|）。
    """
    cases: list[tuple[str, str, str]] = []

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()

        if not line.startswith("|"):
            continue
        if line.startswith("| 问题") or set(line) <= set("|-: "):
            continue

        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) >= 3:
            cases.append((cells[0], cells[1], cells[2]))

    return cases
