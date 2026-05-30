"""scholar collector：谷歌学术论文。优先 PDF 全文（docling），否则抓落地页正文。"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from ...config import Settings
from ...schema import Candidate, RawDoc, Source

_MIN_LEN = 300


class ScholarCollector:
    source = Source.SCHOLAR

    def __init__(self, settings: Settings):
        self.settings = settings

    async def collect(self, candidate: Candidate) -> RawDoc | None:
        pdf_url = candidate.extra.get("pdf_url", "")
        text = ""
        # 1) 有 PDF：下载（走代理）后用 docling 解析全文
        if pdf_url:
            text = await asyncio.to_thread(self._pdf_text, pdf_url) or ""
        # 2) 无 PDF 或解析失败：退化为抓论文落地页（摘要/正文）
        if len(text) < _MIN_LEN:
            text = await self._landing_text(candidate) or text
        if not text or len(text) < _MIN_LEN:
            return None
        return RawDoc(
            source=Source.SCHOLAR,
            url=candidate.url,
            title=candidate.title,
            text=text,
            subtopic=candidate.subtopic,
            meta={
                "citations": candidate.signals.get("citations", 0),
                "year": candidate.signals.get("year", 0),
                "pdf_url": pdf_url,
                "raw_score": candidate.raw_score,
            },
        )

    def _pdf_text(self, pdf_url: str) -> str | None:
        """下载 PDF（带代理）到临时文件，再用 docling 解析，避免 docling 直连失败。"""
        try:
            import httpx
            from docling.document_converter import DocumentConverter

            from ..._http import make_httpx_client

            with make_httpx_client() as client:
                resp = client.get(pdf_url, follow_redirects=True)
                resp.raise_for_status()
                data = resp.content
            if not data or len(data) < 1024:
                return None
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
                f.write(data)
                tmp = Path(f.name)
            try:
                result = DocumentConverter().convert(str(tmp))
                return result.document.export_to_markdown()
            finally:
                tmp.unlink(missing_ok=True)
        except Exception:
            return None

    async def _landing_text(self, candidate: Candidate) -> str | None:
        """抓论文落地页（arXiv/出版商/repec 等）正文，复用 web 抓取。"""
        try:
            from .web import WebCollector

            doc = await WebCollector(self.settings).collect(candidate)
            return doc.text if doc else None
        except Exception:
            return None
