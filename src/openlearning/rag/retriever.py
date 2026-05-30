"""retriever：对某方向 LanceDB collection 做向量 + FTS 混合检索（RRF 融合）。"""

from __future__ import annotations

from pathlib import Path

from ..embed import Embedder
from ..pipeline.store import TABLE_NAME
from ..schema import Chunk, RetrievedChunk, Source

_RRF_K = 60  # 倒数排名融合常数
_SYNTHESIS_BOOST = 1.3  # 综合笔记块的融合分加权（优先返回高密度知识）


def _row_to_chunk(row: dict) -> Chunk:
    return Chunk(
        chunk_id=row.get("chunk_id", ""),
        text=row.get("text", ""),
        url=row.get("url", ""),
        source=Source(row.get("source", "web")),
        title=row.get("title", ""),
        subtopic=row.get("subtopic", ""),
        kind=row.get("kind", "raw"),
    )


class Retriever:
    def __init__(self, lancedb_path: Path, embedder: Embedder):
        self.path = lancedb_path
        self.embedder = embedder

    def _table(self):
        import lancedb

        db = lancedb.connect(str(self.path))
        if TABLE_NAME not in db.table_names():
            return None
        return db.open_table(TABLE_NAME)

    def search(self, query: str, *, top_k: int = 8) -> list[RetrievedChunk]:
        """向量检索 + 全文检索 RRF 融合，返回 top_k 命中块。"""
        tbl = self._table()
        if tbl is None:
            return []

        fetch = top_k * 3
        # 向量检索
        qvec = self.embedder.embed([query], input_type="query")[0]
        try:
            vec_rows = tbl.search(qvec).metric("cosine").limit(fetch).to_list()
        except Exception:
            vec_rows = []
        # 全文检索
        try:
            fts_rows = tbl.search(query, query_type="fts").limit(fetch).to_list()
        except Exception:
            fts_rows = []

        # RRF 融合
        scores: dict[str, float] = {}
        rows_by_id: dict[str, dict] = {}
        for rank, row in enumerate(vec_rows):
            cid = row.get("chunk_id", "")
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (_RRF_K + rank)
            rows_by_id[cid] = row
        for rank, row in enumerate(fts_rows):
            cid = row.get("chunk_id", "")
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (_RRF_K + rank)
            rows_by_id.setdefault(cid, row)

        # 综合笔记块加权，让高密度知识优先
        for cid, row in rows_by_id.items():
            if row.get("kind") == "synthesis":
                scores[cid] *= _SYNTHESIS_BOOST

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [
            RetrievedChunk(chunk=_row_to_chunk(rows_by_id[cid]), score=score)
            for cid, score in ranked
        ]
