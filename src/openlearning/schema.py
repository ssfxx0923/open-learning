"""跨阶段共享的数据模型（流水线各阶段的数据契约）。"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class Source(str, Enum):
    """数据源类型。"""

    WEB = "web"          # 普通网页 / CSDN / 博客园 / 知乎
    GITHUB = "github"    # GitHub 仓库
    SCHOLAR = "scholar"  # 谷歌学术论文
    VIDEO = "video"      # B站 / YouTube 字幕


class Intent(str, Enum):
    """调研意图（对应报告三章）。"""

    INSPIRATION = "inspiration"  # 灵感
    PITFALL = "pitfall"          # 避坑指南
    STANDARD = "standard"        # 行业规范


class SubTopic(BaseModel):
    """调研计划中的一个子主题。"""

    name: str
    rationale: str = ""
    queries: list[str] = Field(default_factory=list)


class ResearchPlan(BaseModel):
    """planner 产出：把一个方向拆成结构化调研计划。"""

    direction: str
    summary: str = ""
    subtopics: list[SubTopic] = Field(default_factory=list)
    # 每个数据源分配的搜索查询词
    source_queries: dict[Source, list[str]] = Field(default_factory=dict)


class Candidate(BaseModel):
    """search 产出：一个待抓取候选（URL/视频ID/仓库等）。"""

    source: Source
    url: str
    title: str = ""
    subtopic: str = ""
    # 抓取前的廉价信号（搜索分、stars、播放量、年份等），供 prefilter 排序
    signals: dict[str, float] = Field(default_factory=dict)
    raw_score: float = 0.0  # prefilter 计算的综合排序分
    extra: dict[str, str] = Field(default_factory=dict)  # 源特定数据，如 scholar 的 pdf_url


class RawDoc(BaseModel):
    """collector 产出：抓取并清洗后的原始文档。"""

    source: Source
    url: str
    title: str = ""
    text: str = ""
    subtopic: str = ""
    content_hash: str = ""  # clean 阶段填充，用于去重
    meta: dict = Field(default_factory=dict)


class DocSummary(BaseModel):
    """summarize 产出：逐文档结构化摘要 + 质量评分（入库门槛）。"""

    url: str
    source: Source
    subtopic: str = ""
    summary: str = ""
    quality_score: int = 0  # 0-5，LLM-as-judge
    is_tutorial: bool = False
    intent: list[Intent] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    why: str = ""  # 评分理由


class Chunk(BaseModel):
    """chunk 产出：带来源元数据的文本块，待向量化入库。"""

    chunk_id: str
    text: str
    url: str
    source: Source
    title: str = ""
    subtopic: str = ""
    kind: str = "raw"  # "raw"(原始资料) | "synthesis"(综合笔记)


class RetrievedChunk(BaseModel):
    """retriever 产出：命中的块 + 相关度分。"""

    chunk: Chunk
    score: float


class SourceRef(BaseModel):
    """全库统一的来源登记项，保证综合笔记里的 [n] 引用一致。"""

    idx: int
    url: str
    title: str = ""
    source: Source = Source.WEB


class SubtopicNote(BaseModel):
    """synthesize 产出：某子主题的深度综合笔记。"""

    subtopic: str
    markdown: str = ""          # 结构化深度笔记正文
    source_indices: list[int] = Field(default_factory=list)  # 引用到的全局来源编号
    n_sources: int = 0          # 该子主题合格源数
