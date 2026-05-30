"""video collector：仅取字幕，绝不下载视频。

- YouTube：youtube-transcript-api（纯 HTTP 取 timedtext）。
- B站：直连字幕 API（重写自油猴脚本逻辑），需 SESSDATA cookie。
    1) GET /x/web-interface/view?bvid=<bvid>          -> cid, title
    2) GET /x/player/wbi/v2?bvid=&cid=                -> data.subtitle.subtitles[].subtitle_url
    3) GET <subtitle_url>                             -> JSON body[] 时间轴文本
- 无字幕视频：返回 None（跳过）。
"""

from __future__ import annotations

import asyncio
import re
from urllib.parse import parse_qs, urlparse

from ...config import Settings
from ...schema import Candidate, RawDoc, Source

BILI_VIEW_API = "https://api.bilibili.com/x/web-interface/view"
BILI_PLAYER_API = "https://api.bilibili.com/x/player/wbi/v2"
BILI_NAV_API = "https://api.bilibili.com/x/web-interface/nav"
BILI_SEARCH_API = "https://api.bilibili.com/x/web-interface/wbi/search/type"

_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
_YT_LANGS = ["zh-Hans", "zh-Hant", "zh", "en"]
_MIN_LEN = 200

# B站 wbi 签名所需的固定置换表
_WBI_TAB = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35,
    27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13,
    37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4,
    22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
]


def _wbi_mixin_key(img_key: str, sub_key: str) -> str:
    s = img_key + sub_key
    return "".join(s[i] for i in _WBI_TAB if i < len(s))[:32]


def _wbi_sign(params: dict, mixin_key: str) -> dict:
    """对参数做 wbi 签名：加 wts、按键排序、md5(query+mixin_key) 得 w_rid。"""
    import hashlib
    import time
    from urllib.parse import urlencode

    p = dict(params)
    p["wts"] = int(time.time())
    p = {k: p[k] for k in sorted(p)}
    p = {k: "".join(c for c in str(v) if c not in "!'()*") for k, v in p.items()}
    p["w_rid"] = hashlib.md5((urlencode(p) + mixin_key).encode()).hexdigest()
    return p


def _bili_cookies(settings) -> dict:
    return {"SESSDATA": settings.bilibili_sessdata} if settings.bilibili_sessdata else {}


def _bili_client():
    """带代理 + B站 UA/Referer 的同步 httpx 客户端。"""
    from ..._http import make_httpx_client

    client = make_httpx_client()
    client.headers.update({"User-Agent": _UA, "Referer": "https://www.bilibili.com/"})
    return client


def _fetch_mixin(client, cookies: dict) -> str | None:
    """预热主页拿 buvid，再从 nav 取 wbi 密钥并算 mixin_key。"""
    try:
        client.get("https://www.bilibili.com/", cookies=cookies)
    except Exception:
        pass
    nav = client.get(BILI_NAV_API, cookies=cookies).json()
    wbi = (nav.get("data") or {}).get("wbi_img") or {}
    img = (wbi.get("img_url") or "").rsplit("/", 1)[-1].split(".")[0]
    sub = (wbi.get("sub_url") or "").rsplit("/", 1)[-1].split(".")[0]
    if not img or not sub:
        return None
    return _wbi_mixin_key(img, sub)


def bilibili_search(keyword: str, settings, limit: int = 8) -> list[dict]:
    """调用 B站原生 wbi 搜索 API，返回视频候选 [{url, title, play}]。"""
    import re as _re

    cookies = _bili_cookies(settings)
    out: list[dict] = []
    try:
        with _bili_client() as client:
            mixin = _fetch_mixin(client, cookies)
            if not mixin:
                return []
            # order=click 按播放量排序，偏向热门视频（更可能带字幕，命中率更高）
            signed = _wbi_sign(
                {"search_type": "video", "keyword": keyword, "order": "click", "page": 1}, mixin
            )
            data = client.get(BILI_SEARCH_API, params=signed, cookies=cookies).json()
            for it in (data.get("data") or {}).get("result") or []:
                bvid = it.get("bvid")
                if not bvid:
                    continue
                title = _re.sub(r"<[^>]+>", "", it.get("title", ""))  # 去掉 <em> 高亮标签
                out.append(
                    {
                        "url": f"https://www.bilibili.com/video/{bvid}",
                        "title": title,
                        "play": float(it.get("play", 0) or 0),
                    }
                )
                if len(out) >= limit:
                    break
    except Exception:
        return out
    return out


class VideoCollector:
    source = Source.VIDEO

    def __init__(self, settings: Settings):
        self.settings = settings

    async def collect(self, candidate: Candidate) -> RawDoc | None:
        url = candidate.url
        if "bilibili.com" in url:
            bvid = _extract_bvid(url)
            text = await self._bilibili_subtitle(bvid) if bvid else None
        elif "youtube.com" in url or "youtu.be" in url:
            vid = _extract_youtube_id(url)
            text = await self._youtube_transcript(vid) if vid else None
        else:
            return None

        if not text or len(text) < _MIN_LEN:
            return None
        return RawDoc(
            source=Source.VIDEO,
            url=url,
            title=candidate.title,
            text=text,
            subtopic=candidate.subtopic,
            meta={"raw_score": candidate.raw_score},
        )

    async def _youtube_transcript(self, video_id: str) -> str | None:
        return await asyncio.to_thread(self._youtube_sync, video_id)

    def _youtube_sync(self, video_id: str) -> str | None:
        try:
            from youtube_transcript_api import YouTubeTranscriptApi
        except Exception:
            return None

        from ..._http import proxy_url

        proxy = proxy_url()  # socks5://… 经代理才能连上 YouTube
        try:
            # 0.6.x：classmethod + proxies 字典
            if hasattr(YouTubeTranscriptApi, "get_transcript"):
                kw = {"languages": _YT_LANGS}
                if proxy:
                    kw["proxies"] = {"http": proxy, "https": proxy}
                entries = YouTubeTranscriptApi.get_transcript(video_id, **kw)
                return " ".join(e["text"] for e in entries if e.get("text"))
            # 1.x：实例 + proxy_config
            if proxy:
                from youtube_transcript_api.proxies import GenericProxyConfig

                api = YouTubeTranscriptApi(
                    proxy_config=GenericProxyConfig(http_url=proxy, https_url=proxy)
                )
            else:
                api = YouTubeTranscriptApi()
            fetched = api.fetch(video_id, languages=_YT_LANGS)
            return " ".join(s.text for s in fetched if getattr(s, "text", ""))
        except Exception:
            return None

    async def _bilibili_subtitle(self, bvid: str) -> str | None:
        return await asyncio.to_thread(self._bili_sync, bvid)

    def _bili_sync(self, bvid: str) -> str | None:
        """B站字幕：nav 取 wbi 密钥 → view 取 cid → wbi 签名调 player/wbi/v2 → 取字幕。"""
        cookies = _bili_cookies(self.settings)
        try:
            with _bili_client() as client:
                mixin = _fetch_mixin(client, cookies)
                if not mixin:
                    return None
                # 1) cid（view 接口无需签名）
                vr = client.get(BILI_VIEW_API, params={"bvid": bvid}, cookies=cookies).json()
                cid = (vr.get("data") or {}).get("cid")
                if not cid:
                    return None
                # 2) wbi 签名后取字幕列表
                signed = _wbi_sign({"bvid": bvid, "cid": cid}, mixin)
                pr = client.get(BILI_PLAYER_API, params=signed, cookies=cookies).json()
                subs = ((pr.get("data") or {}).get("subtitle") or {}).get("subtitles") or []
                if not subs:
                    return None
                sub_url = subs[0].get("subtitle_url", "")
                if sub_url.startswith("//"):
                    sub_url = "https:" + sub_url
                if not sub_url:
                    return None
                # 3) 字幕正文
                body = client.get(sub_url).json().get("body") or []
                return " ".join(item.get("content", "") for item in body)
        except Exception:
            return None


def _extract_bvid(url: str) -> str | None:
    m = re.search(r"(BV[0-9A-Za-z]+)", url)
    return m.group(1) if m else None


def _extract_youtube_id(url: str) -> str | None:
    parsed = urlparse(url)
    if "youtu.be" in parsed.netloc:
        return parsed.path.lstrip("/").split("/")[0] or None
    qs = parse_qs(parsed.query)
    if "v" in qs:
        return qs["v"][0]
    m = re.search(r"/(?:embed|shorts)/([0-9A-Za-z_-]{11})", parsed.path)
    return m.group(1) if m else None
