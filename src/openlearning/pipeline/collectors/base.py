"""Collector 协议：candidate -> RawDoc。新增数据源只需实现此协议并注册。"""

from __future__ import annotations

from typing import Protocol

from ...config import Settings
from ...schema import Candidate, RawDoc, Source


class Collector(Protocol):
    """单一数据源的抓取器。"""

    source: Source

    async def collect(self, candidate: Candidate) -> RawDoc | None:
        """抓取一个候选，返回 RawDoc；失败/无内容返回 None。"""
        ...


def get_collector(source: Source, settings: Settings) -> Collector:
    """按数据源返回对应 collector 实例。"""
    from .github import GithubCollector
    from .scholar import ScholarCollector
    from .video import VideoCollector
    from .web import WebCollector

    mapping = {
        Source.WEB: WebCollector,
        Source.GITHUB: GithubCollector,
        Source.SCHOLAR: ScholarCollector,
        Source.VIDEO: VideoCollector,
    }
    return mapping[source](settings)
