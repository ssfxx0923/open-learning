"""prefilter：抓取前的廉价质量启发式，对候选排序并淘汰明显低质项。

信号：搜索相关度分、新鲜度、域名声誉、GitHub stars/活跃度、视频播放量、论文引用数。
"""

from __future__ import annotations

import math
from urllib.parse import urlparse

from ..schema import Candidate, Source

# 内容农场 / 低质域名黑名单（可扩展）
DOMAIN_BLACKLIST: set[str] = {
    "baidu.com",       # 多为聚合/竞价
    "163.com",
    "sohu.com",
}

# 高声誉域名加权
DOMAIN_BOOST: dict[str, float] = {
    "github.com": 1.5,
    "stackoverflow.com": 1.4,
    "docs.python.org": 1.6,
    "developer.mozilla.org": 1.6,
    "arxiv.org": 1.4,
    "zhihu.com": 1.1,
    "juejin.cn": 1.1,
}


def _domain(url: str) -> str:
    try:
        host = urlparse(url).netloc.lower()
        return host[4:] if host.startswith("www.") else host
    except Exception:
        return ""


def _score(c: Candidate) -> float:
    """按源类型组合信号得到综合排序分。"""
    sig = c.signals
    if c.source == Source.GITHUB:
        stars = sig.get("stars", 0)
        freshness = max(0.0, 1.0 - sig.get("pushed_days_ago", 9999) / 730.0)  # 2年内线性
        return math.log1p(stars) + 2.0 * freshness
    if c.source == Source.SCHOLAR:
        return math.log1p(sig.get("citations", 0)) + max(0.0, (sig.get("year", 0) - 2010) / 10.0)
    if c.source == Source.VIDEO:
        # 视频：B站候选带播放量；通用搜索来的视频带 search_score。两者取其一。
        if "play_count" in sig:
            return math.log1p(sig.get("play_count", 0))
        return sig.get("search_score", 0.0) * DOMAIN_BOOST.get(_domain(c.url), 1.0)
    # WEB：搜索分 + 域名声誉
    base = sig.get("search_score", 0.0)
    return base * DOMAIN_BOOST.get(_domain(c.url), 1.0)


def score_and_rank(candidates: list[Candidate]) -> list[Candidate]:
    """计算每个候选的 raw_score，过滤黑名单，按分降序返回。"""
    kept = []
    for c in candidates:
        dom = _domain(c.url)
        if any(dom == b or dom.endswith("." + b) for b in DOMAIN_BLACKLIST):
            continue
        c.raw_score = _score(c)
        kept.append(c)
    kept.sort(key=lambda c: c.raw_score, reverse=True)
    return kept
