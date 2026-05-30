"""search：查询词 -> 各源候选。包含通用搜索 provider 抽象。"""

from __future__ import annotations

import datetime as _dt
import re
from typing import Protocol

from ..config import Settings
from ..schema import Candidate, ResearchPlan, Source


class SearchProvider(Protocol):
    """通用网页搜索 provider 协议（Tavily / DuckDuckGo 实现）。"""

    def search(self, query: str, *, max_results: int = 10) -> list[Candidate]: ...


class TavilyProvider:
    def __init__(self, api_key: str):
        from tavily import TavilyClient

        self._client = TavilyClient(api_key=api_key)

    def search(self, query: str, *, max_results: int = 10) -> list[Candidate]:
        resp = self._client.search(query, max_results=max_results)
        out = []
        for r in resp.get("results", []):
            out.append(
                Candidate(
                    source=Source.WEB,
                    url=r.get("url", ""),
                    title=r.get("title", ""),
                    signals={"search_score": float(r.get("score", 0.0))},
                )
            )
        return [c for c in out if c.url]


class DuckDuckGoProvider:
    def search(self, query: str, *, max_results: int = 10) -> list[Candidate]:
        try:
            from ddgs import DDGS  # 新包名
        except ImportError:
            from duckduckgo_search import DDGS  # 旧包名回退

        from .._http import proxy_url

        out = []
        proxy = proxy_url()  # 规整 socks:// -> socks5://，兼容本机代理
        with DDGS(proxy=proxy) as ddgs:
            for i, r in enumerate(ddgs.text(query, max_results=max_results)):
                out.append(
                    Candidate(
                        source=Source.WEB,
                        url=r.get("href", ""),
                        title=r.get("title", ""),
                        # DDG 无相关度分，用名次倒数近似
                        signals={"search_score": 1.0 / (i + 1)},
                    )
                )
        return [c for c in out if c.url]


def get_search_provider(settings: Settings) -> SearchProvider:
    """按配置返回通用搜索 provider；Tavily 无 key 时回退 DuckDuckGo。"""
    if settings.search_provider == "tavily" and settings.tavily_api_key:
        return TavilyProvider(settings.tavily_api_key)
    return DuckDuckGoProvider()


# ---------- 各源候选采集 ----------


def _safe_search(provider: SearchProvider, query: str, n: int) -> list[Candidate]:
    """单条查询容错：网络/接口异常时返回空，不中断整轮采集。"""
    for _ in range(2):
        try:
            return provider.search(query, max_results=n)
        except Exception:
            continue
    return []


def _web_candidates(plan: ResearchPlan, settings: Settings, per_query: int) -> list[Candidate]:
    provider = get_search_provider(settings)
    out = []
    for st in plan.subtopics:
        for q in st.queries or [st.name]:
            for c in _safe_search(provider, q, per_query):
                c.subtopic = st.name
                out.append(c)
    return out


def _github_candidates(plan: ResearchPlan, settings: Settings, per_query: int) -> list[Candidate]:
    from github import Auth, Github

    gh = Github(auth=Auth.Token(settings.github_token)) if settings.github_token else Github()
    now = _dt.datetime.now(_dt.timezone.utc)
    out = []
    for st in plan.subtopics:
        q = st.queries[0] if st.queries else st.name
        try:
            repos = gh.search_repositories(query=q, sort="stars", order="desc")
            for repo in repos[:per_query]:
                pushed = repo.pushed_at
                days = (now - pushed).days if pushed else 9999
                out.append(
                    Candidate(
                        source=Source.GITHUB,
                        url=repo.html_url,
                        title=repo.full_name,
                        subtopic=st.name,
                        signals={"stars": float(repo.stargazers_count), "pushed_days_ago": days},
                    )
                )
        except Exception:
            continue
    return out


def _scholar_candidates(plan: ResearchPlan, settings: Settings, per_query: int) -> list[Candidate]:
    if not settings.serpapi_api_key:
        return []
    from serpapi import GoogleSearch

    out = []
    for st in plan.subtopics:
        q = st.queries[0] if st.queries else st.name
        params = {
            "engine": "google_scholar",
            "q": q,
            "api_key": settings.serpapi_api_key,
            "num": per_query,
        }
        try:
            results = GoogleSearch(params).get_dict().get("organic_results", [])
        except Exception:
            continue
        for r in results[:per_query]:
            pub = r.get("publication_info", {}).get("summary", "")
            year = _extract_year(pub)
            cited = r.get("inline_links", {}).get("cited_by", {}).get("total", 0)
            resources = r.get("resources") or []
            pdf_url = resources[0].get("link", "") if resources else ""
            out.append(
                Candidate(
                    source=Source.SCHOLAR,
                    url=r.get("link", ""),
                    title=r.get("title", ""),
                    subtopic=st.name,
                    signals={"citations": float(cited or 0), "year": float(year or 0)},
                    extra={"pdf_url": pdf_url},
                )
            )
    return [c for c in out if c.url]


def _video_candidates(plan: ResearchPlan, settings: Settings, per_query: int) -> list[Candidate]:
    """视频候选：YouTube 用通用搜索 site:youtube.com；B站 调原生 wbi 搜索 API。"""
    from .collectors.video import bilibili_search

    provider = get_search_provider(settings)
    out = []
    for st in plan.subtopics:
        q = st.queries[0] if st.queries else st.name
        # YouTube：通用搜索限定域名
        for c in _safe_search(provider, f"{q} site:youtube.com", per_query):
            if "youtube.com" in c.url or "youtu.be" in c.url:
                c.source = Source.VIDEO
                c.subtopic = st.name
                out.append(c)
        # B站：原生搜索 API（相关性 + 字幕命中率都更好）
        try:
            for v in bilibili_search(q, settings, limit=per_query):
                out.append(
                    Candidate(
                        source=Source.VIDEO,
                        url=v["url"],
                        title=v["title"],
                        subtopic=st.name,
                        signals={"play_count": v.get("play", 0.0)},
                    )
                )
        except Exception:
            continue
    return out


def _extract_year(text: str) -> int | None:
    m = re.search(r"(19|20)\d{2}", text or "")
    return int(m.group(0)) if m else None


_DISPATCH = {
    Source.WEB: _web_candidates,
    Source.GITHUB: _github_candidates,
    Source.SCHOLAR: _scholar_candidates,
    Source.VIDEO: _video_candidates,
}


def gather_candidates(
    plan: ResearchPlan, sources: list[Source], settings: Settings, per_query: int = 5
) -> list[Candidate]:
    """对计划中的查询词，按各源生成候选列表（已按 URL 去重）。"""
    seen: set[str] = set()
    out: list[Candidate] = []
    for src in sources:
        fn = _DISPATCH.get(src)
        if not fn:
            continue
        try:
            cands = fn(plan, settings, per_query)
        except Exception:
            cands = []  # 某个源整体失败不影响其他源
        for c in cands:
            if c.url in seen:
                continue
            seen.add(c.url)
            out.append(c)
    return out
