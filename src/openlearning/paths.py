"""数据目录布局：每个方向一个 data/<slug>/ 目录。"""

from __future__ import annotations

import re
from pathlib import Path

DATA_ROOT = Path("data")


def slugify(direction: str) -> str:
    """方向名 -> 目录安全的 slug（保留中文，替换空白/非法字符）。"""
    s = direction.strip().lower()
    s = re.sub(r"[\s/\\]+", "-", s)
    s = re.sub(r"[^\w一-鿿-]", "", s)
    return s or "untitled"


class DirectionPaths:
    """某个方向的所有产物路径。"""

    def __init__(self, direction: str, root: Path = DATA_ROOT):
        self.direction = direction
        self.slug = slugify(direction)
        self.base = root / self.slug

    @property
    def raw(self) -> Path:
        return self.base / "raw"

    @property
    def kb(self) -> Path:
        """结构化知识库目录：overview.md + 各子主题笔记。"""
        return self.base / "kb"

    @property
    def overview(self) -> Path:
        return self.kb / "overview.md"

    def note(self, subtopic: str) -> Path:
        """某子主题的深度笔记路径。"""
        return self.kb / f"{slugify(subtopic)}.md"

    @property
    def manifest(self) -> Path:
        return self.base / "manifest.json"

    @property
    def lancedb(self) -> Path:
        return self.base / "lancedb"

    def ensure(self) -> None:
        """创建目录骨架。"""
        self.raw.mkdir(parents=True, exist_ok=True)
        self.kb.mkdir(parents=True, exist_ok=True)
        self.lancedb.mkdir(parents=True, exist_ok=True)
