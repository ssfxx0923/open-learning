"""runner：编排迭代式调研流水线，把深度知识库写入 data/<slug>/。"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone

from ..config import Settings, get_settings
from ..embed import Embedder
from ..llm import LLMClient, parallel_map
from ..paths import DirectionPaths
from ..schema import Candidate, DocSummary, RawDoc, ResearchPlan, Source
from . import chunk, clean, planner, prefilter, search, summarize, sufficiency, synthesize
from .collectors.base import get_collector
from .store import VectorStore

_CONCURRENCY = 5
_STAGE_ORDER = ["plan", "gather", "store", "synthesize"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _save_raw(paths: DirectionPaths, docs: list[RawDoc]) -> None:
    paths.raw.mkdir(parents=True, exist_ok=True)
    for d in docs:
        fname = (d.content_hash or str(abs(hash(d.url))))[:16] + ".json"
        (paths.raw / fname).write_text(d.model_dump_json(indent=2), encoding="utf-8")


def _load_raw(paths: DirectionPaths) -> list[RawDoc]:
    if not paths.raw.exists():
        return []
    return [
        RawDoc.model_validate_json(f.read_text(encoding="utf-8"))
        for f in sorted(paths.raw.glob("*.json"))
    ]


def _write_manifest(paths: DirectionPaths, data: dict) -> None:
    paths.manifest.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_manifest(paths: DirectionPaths) -> dict:
    if paths.manifest.exists():
        return json.loads(paths.manifest.read_text(encoding="utf-8"))
    return {}


async def _collect_all(
    candidates: list[Candidate], settings: Settings, per_source_cap: int, total_cap: int
) -> list[RawDoc]:
    """按源限额并发抓取候选，返回成功的 RawDoc。"""
    by_source: dict[Source, list[Candidate]] = {}
    for c in candidates:
        by_source.setdefault(c.source, []).append(c)
    selected: list[Candidate] = []
    for src, lst in by_source.items():
        selected.extend(lst[:per_source_cap])
    selected = selected[:total_cap]

    sem = asyncio.Semaphore(_CONCURRENCY)
    collectors = {src: get_collector(src, settings) for src in by_source}

    async def _one(c: Candidate) -> RawDoc | None:
        async with sem:
            try:
                return await collectors[c.source].collect(c)
            except Exception:
                return None

    results = await asyncio.gather(*(_one(c) for c in selected))
    return [r for r in results if r is not None]


def _gather_iterative(
    direction: str,
    plan: ResearchPlan,
    sources: list[Source],
    settings: Settings,
    llm: LLMClient,
    embedder: Embedder,
    per_source_cap: int,
    manifest: dict,
) -> tuple[list[RawDoc], list[DocSummary]]:
    """迭代多轮采集：广撒 -> 质量门槛 -> 评估覆盖 -> 对薄弱子主题追加查询补全。"""
    seen_urls: set[str] = set()
    seen_hashes: set[str] = set()
    all_summaries: list[DocSummary] = []
    qualified_docs: list[RawDoc] = []
    per_st_count: dict[str, int] = {st.name: 0 for st in plan.subtopics}
    trackers: dict[str, sufficiency.SaturationTracker] = {}
    rounds_log: list[dict] = []

    active_plan = plan
    for rnd in range(settings.max_rounds):
        # 采集（跨轮按 URL 去重）
        candidates = [
            c
            for c in search.gather_candidates(active_plan, sources, settings)
            if c.url not in seen_urls
        ]
        for c in candidates:
            seen_urls.add(c.url)
        ranked = prefilter.score_and_rank(candidates)
        remaining = max(0, settings.max_total_docs - len(all_summaries))
        if remaining <= 0:
            break
        docs = asyncio.run(_collect_all(ranked, settings, per_source_cap, remaining))
        docs = clean.clean_docs(docs)
        # 跨轮内容去重
        docs = [d for d in docs if d.content_hash not in seen_hashes]
        for d in docs:
            seen_hashes.add(d.content_hash)

        # 逐篇质量打分：并发执行（独立的 LLM 调用），结果按原顺序处理
        def _judge(doc):
            try:
                return doc, summarize.summarize_doc(doc, llm, direction)
            except Exception:
                return doc, None

        round_qualified = 0
        for doc, s in parallel_map(_judge, docs, workers=settings.llm_concurrency):
            if s is None:
                continue
            all_summaries.append(s)
            if s.quality_score >= settings.quality_threshold:
                qualified_docs.append(doc)
                round_qualified += 1
                if doc.subtopic in per_st_count:
                    per_st_count[doc.subtopic] += 1
                trackers.setdefault(doc.subtopic, sufficiency.SaturationTracker(embedder)).add(s)
            if len(all_summaries) >= settings.max_total_docs:
                break

        rounds_log.append(
            {
                "round": rnd + 1,
                "collected": len(docs),
                "qualified": round_qualified,
                "per_subtopic": dict(per_st_count),
                "queries": [q for st in active_plan.subtopics for q in st.queries],
            }
        )

        # 评估薄弱子主题（仅看原始计划的子主题）
        thin = [
            st.name
            for st in plan.subtopics
            if per_st_count.get(st.name, 0) < settings.target_per_subtopic
            and not (trackers.get(st.name) and trackers[st.name].saturated)
        ]
        if not thin or len(all_summaries) >= settings.max_total_docs or rnd == settings.max_rounds - 1:
            break

        known_points = [s.summary for s in all_summaries if s.quality_score >= settings.quality_threshold]
        active_plan = planner.follow_up_queries(direction, thin, known_points, llm)
        if not active_plan.subtopics:
            break

    manifest["rounds"] = rounds_log
    return qualified_docs, all_summaries


def run_research(
    direction: str,
    sources: list[Source],
    settings: Settings | None = None,
    max_docs: int | None = None,
    *,
    from_stage: str = "plan",
) -> dict:
    """执行迭代调研流水线。from_stage 可从 'store'/'synthesize' 起跑（复用已抓取的 raw）。"""
    settings = settings or get_settings()
    paths = DirectionPaths(direction)
    paths.ensure()
    llm = LLMClient(settings)
    embedder = Embedder(settings)
    per_source_cap = max_docs or settings.max_docs_per_source

    manifest = _read_manifest(paths)
    manifest.setdefault("direction", direction)
    manifest["updated_at"] = _now()
    stages = manifest.setdefault("stages", {})
    start_idx = _STAGE_ORDER.index(from_stage) if from_stage in _STAGE_ORDER else 0

    # ---- 计划 + 迭代采集 ----
    if start_idx <= _STAGE_ORDER.index("gather"):
        # 新一轮调研先清空旧的 raw，避免跨运行累积导致 rebuild 拉到历史残留文档
        for f in paths.raw.glob("*.json"):
            f.unlink()
        plan = planner.make_plan(direction, llm, sources)
        manifest["plan"] = plan.model_dump(mode="json")
        stages["plan"] = _now()

        qualified_docs, summaries = _gather_iterative(
            direction, plan, sources, settings, llm, embedder, per_source_cap, manifest
        )
        _save_raw(paths, qualified_docs)
        manifest["summaries"] = [s.model_dump(mode="json") for s in summaries]
        manifest["qualified"] = len(qualified_docs)
        stages["gather"] = _now()
    else:
        plan = ResearchPlan.model_validate(manifest["plan"])
        qualified_docs = _load_raw(paths)
        summaries = [DocSummary.model_validate(s) for s in manifest.get("summaries", [])]

    cov = sufficiency.coverage(summaries, plan, settings)
    manifest["coverage"] = cov

    # ---- 深度综合：构建知识库（overview + 子主题笔记）----
    notes, refs = synthesize.build_knowledge_base(
        plan, qualified_docs, cov, paths, llm, workers=settings.llm_concurrency
    )
    manifest["notes"] = [{"subtopic": n.subtopic, "n_sources": n.n_sources} for n in notes]
    stages["synthesize"] = _now()

    # ---- chunk + embed + store（原始资料 raw + 综合笔记 synthesis）----
    store = VectorStore(paths.lancedb, embedder)
    chunk_count = 0
    for doc in qualified_docs:
        chunk_count += store.add(chunk.chunk_doc(doc, kind="raw"))
    for n in notes:
        note_doc = RawDoc(
            source=Source.WEB,
            url=str(paths.note(n.subtopic)),
            title=n.subtopic,
            text=n.markdown,
            subtopic=n.subtopic,
        )
        chunk_count += store.add(chunk.chunk_doc(note_doc, kind="synthesis"))
    store.ensure_indexes()
    manifest["chunks"] = chunk_count
    stages["store"] = _now()

    _write_manifest(paths, manifest)
    return manifest
