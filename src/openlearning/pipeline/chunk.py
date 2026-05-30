"""chunk：把合格文档切成带来源元数据的文本块。"""

from __future__ import annotations

import hashlib

from ..schema import Chunk, RawDoc


def _split(text: str, chunk_size: int, overlap: int) -> list[str]:
    """按段落聚合到 chunk_size，超出则带 overlap 滑窗切分。"""
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    buf = ""
    for p in paras:
        if len(buf) + len(p) + 2 <= chunk_size:
            buf = f"{buf}\n\n{p}" if buf else p
        else:
            if buf:
                chunks.append(buf)
            # 段落本身超长则硬切
            if len(p) > chunk_size:
                start = 0
                while start < len(p):
                    chunks.append(p[start : start + chunk_size])
                    start += chunk_size - overlap
                buf = ""
            else:
                buf = p
    if buf:
        chunks.append(buf)
    return chunks


def chunk_doc(
    doc: RawDoc, *, chunk_size: int = 1000, overlap: int = 150, kind: str = "raw"
) -> list[Chunk]:
    """切块并保留 url/source/subtopic 元数据。kind 标记原始资料还是综合笔记。"""
    out: list[Chunk] = []
    for i, piece in enumerate(_split(doc.text, chunk_size, overlap)):
        cid = hashlib.sha256(f"{kind}:{doc.url}#{i}".encode()).hexdigest()[:16]
        out.append(
            Chunk(
                chunk_id=cid,
                text=piece,
                url=doc.url,
                source=doc.source,
                title=doc.title,
                subtopic=doc.subtopic,
                kind=kind,
            )
        )
    return out
