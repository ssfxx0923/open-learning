"""synthesize：把合格资料 map-reduce 综合成结构化深度知识库（overview + 子主题笔记）。

这是 V2 的核心产出层，替代 V1 的 toy `write_report`。
"""

from __future__ import annotations

from ..llm import LLMClient, parallel_map
from ..paths import DirectionPaths
from ..schema import RawDoc, ResearchPlan, SourceRef, SubtopicNote

# 单子主题参与综合的最多源数（按质量取前 N，控成本）
_MAX_DOCS_PER_SUBTOPIC = 8
# 单篇 map 抽取读取的正文上限
_MAP_EXCERPT = 12000
# reduce/merge 输出 token 上限（笔记要厚实，给足空间）
_REDUCE_MAX_TOKENS = 7000
# 单次 reduce 喂入的 map 文本字符预算，超出则分批
_REDUCE_BUDGET = 12000

_MAP_SYSTEM = "你是技术资料分析员，擅长从长文中抽取面向特定主题的可操作要点。"

_MAP_PROMPT = """从下面这篇资料中，抽取所有与子主题「{subtopic}」相关的**具体、可操作**的要点。

只保留有信息量的内容：具体做法、步骤、代码/配置片段、参数、命令、踩坑与原因、最佳实践、数据/结论、工具名与用法、取舍对比。
丢弃寒暄、营销、与子主题无关的内容。用简洁的中文条目列出，**保留关键代码/命令原样**。
如果这篇资料与该子主题基本无关，只回复「无相关内容」。

资料标题：{title}
资料正文：
{excerpt}"""

_REDUCE_SYSTEM = "你是资深技术作者，把零散资料综合成结构清晰、有深度、可直接上手的知识笔记。"

_REDUCE_PROMPT = """请把下面来自多个来源的要点，综合成一篇关于子主题「{subtopic}」的**深度知识笔记**（Markdown）。

写作要求：
- **尽量详尽、充分展开**：每个小节都要写透，给出尽可能多的具体细节、步骤、参数、命令、代码示例与数据，而不是罗列空泛的一句话要点。宁长勿短。
- 保留并解释关键代码/命令/配置；能举例就举例。
- 跨来源综合：归纳共识、指出分歧或不同方案的取舍。
- 每个关键论断后用 [n] 标注来源编号（n 用下方要点里已带的来源编号，不要编造）。
- 按以下小节组织（无内容的小节可省略，但尽量都覆盖）：
  ## 概述
  ## 关键概念与技术
  ## 实操做法（含代码/配置）
  ## 选型与取舍
  ## 💡 可借鉴的灵感
  ## ⚠️ 避坑
  ## 📐 行业规范 / 最佳实践
  ## 工具与资源
- 不要自己写「来源」清单，来源链接由程序统一附加。

各来源要点（每段前的 [n] 是来源编号）：
{points}"""

_MERGE_PROMPT = """下面是同一子主题「{subtopic}」的多份**部分笔记**，请合并去重成一篇连贯的深度笔记，沿用相同的小节结构与 [n] 引用，不要丢失具体细节与代码：

{partials}"""

_OVERVIEW_SYSTEM = "你是技术调研负责人，擅长把多篇专题笔记整合成全局导航与洞察。"

_OVERVIEW_PROMPT = """请为方向「{direction}」撰写知识库总览 overview.md（Markdown）。

方向调研重点：{summary}

各子主题（名称 | 合格源数 | 概述节选）：
{digests}

覆盖度数据（哪些子主题资料充分/不足）：{coverage}

请包含：
## 方向简介
## 子主题地图（它们之间如何关联、建议阅读顺序，并用 Markdown 链接指向各子主题笔记文件）
## 🌐 跨子主题洞察（贯穿全局的核心灵感、最高频的坑、通用行业规范）
## 🕳️ 已知空白（资料不足、需后续补充的部分）

子主题笔记文件名规则：`./{{子主题slug}}.md`，下面会给出每个子主题对应的文件名。
子主题文件映射：{files}"""


def build_source_registry(docs: list[RawDoc]) -> tuple[list[SourceRef], dict[str, int]]:
    """为所有合格文档建立全局来源登记表（1-based 编号）。"""
    refs: list[SourceRef] = []
    url2idx: dict[str, int] = {}
    for d in docs:
        if d.url in url2idx:
            continue
        idx = len(refs) + 1
        url2idx[d.url] = idx
        refs.append(SourceRef(idx=idx, url=d.url, title=d.title, source=d.source))
    return refs, url2idx


def _map_doc(doc: RawDoc, subtopic: str, idx: int, llm: LLMClient) -> str:
    """抽取单篇资料中面向该子主题的要点，带来源编号前缀。"""
    try:
        out = llm.complete(
            _MAP_PROMPT.format(subtopic=subtopic, title=doc.title, excerpt=doc.text[:_MAP_EXCERPT]),
            system=_MAP_SYSTEM,
            strong=False,
        ).strip()
    except Exception:
        return ""
    if not out or "无相关内容" in out[:20]:
        return ""
    return f"[{idx}] 来源《{doc.title or doc.url}》：\n{out}"


def _reduce(subtopic: str, blocks: list[str], llm: LLMClient) -> str:
    """把要点块综合成深度笔记；超预算则分批 reduce 再合并。"""
    blocks = [b for b in blocks if b]
    if not blocks:
        return ""

    # 按字符预算分批
    batches: list[list[str]] = []
    cur: list[str] = []
    size = 0
    for b in blocks:
        if size + len(b) > _REDUCE_BUDGET and cur:
            batches.append(cur)
            cur, size = [], 0
        cur.append(b)
        size += len(b)
    if cur:
        batches.append(cur)

    partials = []
    for batch in batches:
        try:
            partials.append(
                llm.complete(
                    _REDUCE_PROMPT.format(subtopic=subtopic, points="\n\n".join(batch)),
                    system=_REDUCE_SYSTEM,
                    strong=True,
                    max_tokens=_REDUCE_MAX_TOKENS,
                )
            )
        except Exception:
            continue

    if not partials:
        # 综合调用全部失败：退化为保留 map 抽取内容，避免整子主题丢失
        return "## 要点摘录（自动综合失败，保留原始抽取）\n\n" + "\n\n".join(blocks)
    if len(partials) == 1:
        return partials[0]
    # 合并多份部分笔记
    try:
        return llm.complete(
            _MERGE_PROMPT.format(subtopic=subtopic, partials="\n\n---\n\n".join(partials)),
            system=_REDUCE_SYSTEM,
            strong=True,
            max_tokens=_REDUCE_MAX_TOKENS,
        )
    except Exception:
        return "\n\n".join(partials)


def synthesize_subtopic(
    subtopic: str, docs_s: list[RawDoc], url2idx: dict[str, int], llm: LLMClient
) -> SubtopicNote:
    """综合某子主题的所有合格源 -> 一篇深度笔记。"""
    docs_s = docs_s[:_MAX_DOCS_PER_SUBTOPIC]
    blocks = [_map_doc(d, subtopic, url2idx.get(d.url, 0), llm) for d in docs_s]
    markdown = _reduce(subtopic, blocks, llm)
    used = sorted({url2idx[d.url] for d in docs_s if d.url in url2idx})
    return SubtopicNote(
        subtopic=subtopic, markdown=markdown, source_indices=used, n_sources=len(docs_s)
    )


def _append_sources(markdown: str, indices: list[int], refs: list[SourceRef]) -> str:
    """在笔记尾部附真实来源链接表。"""
    by_idx = {r.idx: r for r in refs}
    lines = ["", "---", "### 来源"]
    for i in indices:
        r = by_idx.get(i)
        if r:
            lines.append(f"[{i}] {r.title or r.url} — {r.url}")
    return markdown + "\n".join(lines)


def write_overview(
    direction: str,
    summary: str,
    notes: list[SubtopicNote],
    coverage_report: dict,
    paths: DirectionPaths,
    llm: LLMClient,
) -> str:
    """生成 overview.md 内容。"""
    digests, files = [], []
    for n in notes:
        head = (n.markdown[:500] + "…") if len(n.markdown) > 500 else n.markdown
        digests.append(f"### {n.subtopic}（{n.n_sources} 源）\n{head}")
        files.append(f"{n.subtopic} -> ./{paths.note(n.subtopic).name}")
    try:
        return llm.complete(
            _OVERVIEW_PROMPT.format(
                direction=direction,
                summary=summary or direction,
                digests="\n\n".join(digests) or "（暂无子主题笔记）",
                coverage=coverage_report,
                files="\n".join(files),
            ),
            system=_OVERVIEW_SYSTEM,
            strong=True,
        )
    except Exception:
        # 兜底：用目录式 overview
        toc = "\n".join(f"- [{n.subtopic}](./{paths.note(n.subtopic).name})" for n in notes)
        return f"# {direction} 知识库\n\n{summary}\n\n## 子主题\n{toc}\n"


def build_knowledge_base(
    plan: ResearchPlan,
    qualified_docs: list[RawDoc],
    coverage_report: dict,
    paths: DirectionPaths,
    llm: LLMClient,
    workers: int = 6,
) -> tuple[list[SubtopicNote], list[SourceRef]]:
    """构建整个知识库：逐子主题深度笔记 + overview，写入 kb/，返回笔记与来源表。

    各子主题的综合互相独立，按 workers 并发执行（每个子主题内部 map 仍串行，避免线程过度膨胀）。
    """
    paths.kb.mkdir(parents=True, exist_ok=True)
    # 清掉上一次的旧笔记，避免遗留不属于本次计划的“幽灵”子主题文件
    for old in paths.kb.glob("*.md"):
        old.unlink()
    refs, url2idx = build_source_registry(qualified_docs)

    # 按子主题分组并并发综合
    targets = [(st.name, [d for d in qualified_docs if d.subtopic == st.name]) for st in plan.subtopics]
    targets = [(name, ds) for name, ds in targets if ds]
    raw_notes = parallel_map(
        lambda t: synthesize_subtopic(t[0], t[1], url2idx, llm), targets, workers=workers
    )

    # 文件写入在主线程顺序进行
    notes: list[SubtopicNote] = []
    for note in raw_notes:
        if not note.markdown.strip():
            continue
        body = _append_sources(note.markdown, note.source_indices, refs)
        paths.note(note.subtopic).write_text(f"# {note.subtopic}\n\n{body}", encoding="utf-8")
        note.markdown = body
        notes.append(note)

    overview = write_overview(plan.direction, plan.summary, notes, coverage_report, paths, llm)
    paths.overview.write_text(overview, encoding="utf-8")
    return notes, refs
