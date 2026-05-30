"""store：切块 -> embedding -> 写入该方向的 LanceDB collection。"""

from __future__ import annotations

from pathlib import Path

from ..embed import Embedder
from ..schema import Chunk

TABLE_NAME = "chunks"


class VectorStore:
    """某方向的 LanceDB 向量库封装（向量索引 + FTS 索引）。"""

    def __init__(self, lancedb_path: Path, embedder: Embedder):
        self.path = lancedb_path
        self.embedder = embedder
        self._db = None

    def _connect(self):
        if self._db is None:
            import lancedb

            self.path.mkdir(parents=True, exist_ok=True)
            self._db = lancedb.connect(str(self.path))
        return self._db

    def add(self, chunks: list[Chunk]) -> int:
        """向量化并写入；表不存在则建表。返回写入条数。"""
        if not chunks:
            return 0
        vectors = self.embedder.embed([c.text for c in chunks])
        rows = [
            {
                "chunk_id": c.chunk_id,
                "text": c.text,
                "url": c.url,
                "source": c.source.value,
                "title": c.title,
                "subtopic": c.subtopic,
                "kind": c.kind,
                "vector": v,
            }
            for c, v in zip(chunks, vectors)
        ]
        db = self._connect()
        if TABLE_NAME in db.table_names():
            db.open_table(TABLE_NAME).add(rows)
        else:
            db.create_table(TABLE_NAME, data=rows)
        return len(rows)

    def ensure_indexes(self) -> None:
        """建立/更新全文检索索引；向量索引在数据量足够时建立（否则走暴力检索）。"""
        db = self._connect()
        if TABLE_NAME not in db.table_names():
            return
        tbl = db.open_table(TABLE_NAME)
        try:
            tbl.create_fts_index("text", replace=True)
        except Exception:
            pass
        try:
            tbl.create_index(metric="cosine", vector_column_name="vector")
        except Exception:
            pass  # 数据量不足时跳过，检索仍可暴力进行
