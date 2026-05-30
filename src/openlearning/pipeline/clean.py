"""clean：去重 + 去样板 + 归一化。先于质量打分以省 LLM 调用。"""

from __future__ import annotations

import hashlib
import re

from ..schema import RawDoc

_MIN_LEN = 200


def content_hash(text: str) -> str:
    """正文 SHA256（基于归一化后的文本，用于内容级去重）。"""
    norm = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _normalize(text: str) -> str:
    """剥离常见样板：多余空行、导航/页脚式短行、连续重复行。"""
    lines = [ln.rstrip() for ln in text.splitlines()]
    out: list[str] = []
    prev = None
    for ln in lines:
        stripped = ln.strip()
        # 跳过连续重复行
        if stripped and stripped == prev:
            continue
        out.append(ln)
        prev = stripped
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text)  # 压缩多余空行
    return text.strip()


def clean_docs(docs: list[RawDoc]) -> list[RawDoc]:
    """URL + 内容哈希双重去重；剥离样板；过滤过短正文。"""
    seen_urls: set[str] = set()
    seen_hashes: set[str] = set()
    out: list[RawDoc] = []
    for doc in docs:
        if doc.url in seen_urls:
            continue
        text = _normalize(doc.text)
        if len(text) < _MIN_LEN:
            continue
        h = content_hash(text)
        if h in seen_hashes:
            continue
        seen_urls.add(doc.url)
        seen_hashes.add(h)
        doc.text = text
        doc.content_hash = h
        out.append(doc)
    return out
