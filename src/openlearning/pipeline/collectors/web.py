"""web collector：crawl4ai 抓普通网页 / CSDN / 博客园 / 知乎，取 fit_markdown。"""

from __future__ import annotations

from ...config import Settings
from ...schema import Candidate, RawDoc, Source

_MIN_LEN = 200  # 正文过短视为无效


class WebCollector:
    source = Source.WEB

    def __init__(self, settings: Settings):
        self.settings = settings

    async def collect(self, candidate: Candidate) -> RawDoc | None:
        from crawl4ai import AsyncWebCrawler, CrawlerRunConfig
        from crawl4ai.async_configs import CacheMode

        config = CrawlerRunConfig(cache_mode=CacheMode.BYPASS)
        try:
            async with AsyncWebCrawler() as crawler:
                result = await crawler.arun(url=candidate.url, config=config)
        except Exception:
            return None

        if not result or not result.success:
            return None
        # 优先 fit_markdown（AI 友好、已过滤样板），回退 raw markdown
        md = getattr(result, "markdown", None)
        text = ""
        if md is not None:
            text = getattr(md, "fit_markdown", None) or getattr(md, "raw_markdown", "") or str(md)
        if len(text) < _MIN_LEN:
            return None
        title = candidate.title or (result.metadata or {}).get("title", "")
        return RawDoc(
            source=Source.WEB,
            url=candidate.url,
            title=title,
            text=text,
            subtopic=candidate.subtopic,
            meta={"raw_score": candidate.raw_score},
        )
