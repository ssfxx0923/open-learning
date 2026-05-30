"""summarize：逐文档摘要 + LLM 质量打分（入库门槛）。

V2 起，知识库的深度综合产出移到 synthesize.py；本模块只负责"质量门槛+轻量摘要"。
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..llm import LLMClient
from ..schema import DocSummary, Intent, RawDoc

_JUDGE_SYSTEM = "你是严格的技术内容审稿人，擅长甄别高质量教程与营销软文。"

_JUDGE_PROMPT = """评估下面这篇资料对「{direction}」方向调研的价值，并产出结构化结果。

标题：{title}
来源：{source}
正文（节选）：
{excerpt}

评分 quality_score（0-5），**相关性是第一道硬门槛**：
- 如果这篇资料**不是明确针对「{direction}」**（只是泛泛而谈、或讲的是另一个主题/领域，即使本身质量不错），quality_score 必须 ≤ 1。
- 在确属本方向的前提下，再按技术深度、准确性、是否实操教程（而非营销软文）打 2-5 分。
intent 从 ["inspiration"(灵感), "pitfall"(避坑), "standard"(行业规范)] 中选 0-3 个。
summary 用 3-5 句中文概括核心要点（含具体结论/数据/坑点）。
why 用一句话说明打分理由，尤其要点明是否切题。"""


class _DocJudgment(BaseModel):
    summary: str = ""
    quality_score: int = 0
    is_tutorial: bool = False
    intent: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    why: str = ""


def summarize_doc(doc: RawDoc, llm: LLMClient, direction: str = "") -> DocSummary:
    """单篇：用廉价模型一次性产出摘要+质量评分。"""
    excerpt = doc.text[:6000]
    judgment = llm.complete_json(
        _JUDGE_PROMPT.format(
            direction=direction, title=doc.title, source=doc.source.value, excerpt=excerpt
        ),
        schema=_DocJudgment,
        system=_JUDGE_SYSTEM,
        strong=False,
    )
    intents = []
    for i in judgment.intent:
        try:
            intents.append(Intent(i))
        except ValueError:
            continue
    return DocSummary(
        url=doc.url,
        source=doc.source,
        subtopic=doc.subtopic,
        summary=judgment.summary,
        quality_score=judgment.quality_score,
        is_tutorial=judgment.is_tutorial,
        intent=intents,
        tags=judgment.tags,
        why=judgment.why,
    )
