"""sufficiency：抓取循环的停止条件判断。

三条任一满足即停：硬预算上限 / 信息饱和（新颖度）/ 计划覆盖度。
"""

from __future__ import annotations

import numpy as np

from ..config import Settings
from ..embed import Embedder
from ..schema import DocSummary, ResearchPlan


class SaturationTracker:
    """增量维护已入库语料的摘要向量，判断新文档是否还有新颖度。"""

    def __init__(self, embedder: Embedder, novelty_threshold: float = 0.15, patience: int = 5):
        self.embedder = embedder
        self.novelty_threshold = novelty_threshold
        self.patience = patience
        self._low_streak = 0
        self._matrix: np.ndarray | None = None  # 已归一化的向量矩阵

    def add(self, summary: DocSummary) -> float:
        """加入一篇摘要，返回其相对已有语料的新颖度 novelty=1-max_sim。"""
        vec = np.asarray(self.embedder.embed([summary.summary])[0], dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm

        if self._matrix is None or len(self._matrix) == 0:
            novelty = 1.0
        else:
            sims = self._matrix @ vec
            novelty = float(1.0 - sims.max())

        if novelty < self.novelty_threshold:
            self._low_streak += 1
        else:
            self._low_streak = 0

        self._matrix = vec[None, :] if self._matrix is None else np.vstack([self._matrix, vec])
        return novelty

    @property
    def saturated(self) -> bool:
        """连续 patience 篇 novelty 低于阈值 -> 信息饱和。"""
        return self._low_streak >= self.patience


def budget_exceeded(total_docs: int, settings: Settings) -> bool:
    """是否超过全局硬上限。"""
    return total_docs >= settings.max_total_docs


def coverage(
    summaries: list[DocSummary], plan: ResearchPlan, settings: Settings, min_per_topic: int = 2
) -> dict:
    """统计每个子主题已有的合格来源数（quality >= 阈值），返回覆盖度报告。"""
    counts: dict[str, int] = {st.name: 0 for st in plan.subtopics}
    for s in summaries:
        if s.quality_score >= settings.quality_threshold and s.subtopic in counts:
            counts[s.subtopic] += 1
    covered = {name: (c >= min_per_topic) for name, c in counts.items()}
    return {
        "per_subtopic": counts,
        "covered": covered,
        "all_covered": all(covered.values()) if covered else False,
        "uncovered": [name for name, ok in covered.items() if not ok],
    }
