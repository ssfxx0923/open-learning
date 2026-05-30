"""planner：用强模型把一个方向拆成结构化 ResearchPlan。"""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..llm import LLMClient
from ..schema import ResearchPlan, Source, SubTopic

_SYSTEM = "你是资深技术调研专家，擅长把一个陌生方向拆解为系统、全面的可检索子主题。"

_PROMPT = """请为下面这个技术方向制定一份**全面深入**的调研计划，最终目标是构建一个能让外行扎实入门并避坑的知识库（覆盖灵感、避坑、行业规范三类价值）。

方向：{direction}

要求：
1. 给出 **6-10 个**核心子主题（subtopics），系统覆盖：核心概念/原理、关键技术与组件、典型架构/方案、生态工具与选型、实战流程、常见坑、最佳实践与规范、性能/安全等横切关注点。
2. 每个子主题给出 **3-5 条**多视角搜索查询词（queries），显式覆盖不同角度，例如：
   - 「{{子主题}} 教程 / 入门」
   - 「{{子主题}} 最佳实践 / 规范」
   - 「{{子主题}} 常见坑 / 踩坑 / 注意事项」
   - 「{{子主题}} 选型对比 / vs 替代方案」
   - 「{{子主题}} 实战案例 / 源码」
   查询应中英文混合、精准，适合搜索引擎与技术社区检索。
3. rationale 用一句话说明该子主题为何重要。
4. summary 用 2-3 句概括该方向的调研重点与边界。"""

_FOLLOWUP_SYSTEM = "你是技术调研专家，擅长发现知识盲区并设计补全检索。"

_FOLLOWUP_PROMPT = """方向「{direction}」的调研已进行若干轮，下面这些子主题**资料仍然不足**，需要补充检索。

资料不足的子主题：{thin}

已经掌握的要点（避免重复检索）：
{known}

请为每个资料不足的子主题，设计 3-4 条**新的、与已有要点不重复**的搜索查询词，重点挖掘尚未覆盖的角度（如更具体的实现细节、边界情况、争议点、最新进展、真实案例）。"""


class _SubTopicDraft(BaseModel):
    name: str
    rationale: str = ""
    queries: list[str] = Field(default_factory=list)


class _PlanDraft(BaseModel):
    summary: str = ""
    subtopics: list[_SubTopicDraft] = Field(default_factory=list)


# 各源查询词的改写后缀：让查询更贴合该源的内容形态
_SOURCE_HINT = {
    Source.GITHUB: "github 开源项目",
    Source.SCHOLAR: "research paper",
    Source.VIDEO: "教程 tutorial",
    Source.WEB: "",
}

# 通用 8 维拆解：当 LLM 计划生成失败时的兜底，适用于几乎任何技术方向，
# 保证即使 planner 失败也能得到一个多子主题的真实知识库，而非塌成单一主题。
_GENERIC_SUBTOPICS = [
    ("核心概念与原理", ["入门 教程", "原理 详解"]),
    ("关键技术与组件", ["关键技术", "核心组件"]),
    ("典型架构与方案", ["架构 设计", "系统 方案"]),
    ("生态工具与选型", ["常用工具 对比", "框架 选型"]),
    ("实战流程与案例", ["实战 案例", "从零搭建"]),
    ("常见坑与避坑", ["常见坑 踩坑", "注意事项"]),
    ("最佳实践与规范", ["最佳实践", "行业规范"]),
    ("性能与安全", ["性能优化", "安全 风险"]),
]


def _generic_draft(direction: str) -> "_PlanDraft":
    return _PlanDraft(
        summary=f"对「{direction}」的全面调研",
        subtopics=[
            _SubTopicDraft(name=name, queries=[f"{direction} {q}" for q in qs])
            for name, qs in _GENERIC_SUBTOPICS
        ],
    )


def make_plan(direction: str, llm: LLMClient, sources: list[Source]) -> ResearchPlan:
    """方向 -> 调研计划（子主题 + 针对各源的查询词）。"""
    try:
        draft = llm.complete_json(
            _PROMPT.format(direction=direction),
            schema=_PlanDraft,
            system=_SYSTEM,
            strong=True,
            max_tokens=8192,
        )
    except Exception:
        # 模型未产出合法 JSON 时退化为通用 8 维拆解，保证仍是多子主题的真实知识库
        draft = _generic_draft(direction)

    # 极端情况下模型返回了合法 JSON 但子主题过少（如只 1 个），也补成通用拆解
    if len(draft.subtopics) < 2:
        draft = _generic_draft(direction)

    # 确保每条查询都带方向上下文，避免泛化查询抓到跨领域的无关内容
    dir_tokens = [t for t in direction.replace("/", " ").split() if t]

    def _anchor(q: str) -> str:
        ql = q.lower()
        if any(t.lower() in ql for t in dir_tokens):
            return q
        return f"{direction} {q}"

    subtopics = [
        SubTopic(
            name=s.name,
            rationale=s.rationale,
            queries=[_anchor(q) for q in (s.queries or [s.name])],
        )
        for s in draft.subtopics
    ]

    # 收集所有查询词，按源附加形态提示生成 source_queries
    base_queries: list[str] = []
    for s in subtopics:
        base_queries.extend(s.queries or [s.name])
    base_queries = list(dict.fromkeys(base_queries))  # 去重保序

    source_queries: dict[Source, list[str]] = {}
    for src in sources:
        hint = _SOURCE_HINT.get(src, "")
        source_queries[src] = [f"{q} {hint}".strip() for q in base_queries]

    return ResearchPlan(
        direction=direction,
        summary=draft.summary,
        subtopics=subtopics,
        source_queries=source_queries,
    )


def follow_up_queries(
    direction: str,
    thin_subtopics: list[str],
    known_points: list[str],
    llm: LLMClient,
) -> ResearchPlan:
    """为资料不足的子主题生成追加查询，返回一个只含这些子主题的迷你计划。"""
    if not thin_subtopics:
        return ResearchPlan(direction=direction, subtopics=[])

    known = "\n".join(f"- {p}" for p in known_points[:40]) or "（暂无）"
    try:
        draft = llm.complete_json(
            _FOLLOWUP_PROMPT.format(
                direction=direction, thin="、".join(thin_subtopics), known=known
            ),
            schema=_PlanDraft,
            system=_FOLLOWUP_SYSTEM,
            strong=True,
            max_tokens=6144,
        )
        # 把模型可能改名的追加子主题，按位置重贴回原始薄弱子主题名，
        # 确保新抓到的文档能在综合阶段匹配回原计划子主题。
        subtopics = []
        for s, original in zip([s for s in draft.subtopics if s.queries], thin_subtopics):
            subtopics.append(SubTopic(name=original, rationale=s.rationale, queries=s.queries))
    except Exception:
        subtopics = []

    # 兜底：模型没给有效追加查询时，用通用角度补
    if not subtopics:
        subtopics = [
            SubTopic(name=name, queries=[f"{name} 实现细节", f"{name} 案例", f"{name} 问题"])
            for name in thin_subtopics
        ]
    return ResearchPlan(direction=direction, summary="", subtopics=subtopics)
