"""统一 embedding 调用层：OpenAI / Voyage。"""

from __future__ import annotations

from .config import Settings, get_settings

# 常见模型维度（建表需要；未知模型则首次调用后探测）
_KNOWN_DIMS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
    "voyage-3": 1024,
    "voyage-3-lite": 512,
    # NVIDIA NIM
    "baai/bge-m3": 1024,
    "nvidia/nv-embedqa-e5-v5": 1024,
    "nvidia/llama-3.2-nv-embedqa-1b-v2": 2048,
}

_BATCH = 64


class Embedder:
    """文本向量化客户端。"""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._client = None
        self._dim: int | None = _KNOWN_DIMS.get(self.settings.embed_model)

    def _openai_client(self):
        """OpenAI 兼容客户端（覆盖 openai 与 nvidia）。"""
        if self._client is None:
            from openai import OpenAI

            from ._http import make_httpx_client

            if self.settings.embed_provider == "nvidia":
                self._client = OpenAI(
                    api_key=self.settings.nvidia_api_key,
                    base_url=self.settings.nvidia_base_url,
                    http_client=make_httpx_client(),
                )
            else:
                self._client = OpenAI(
                    api_key=self.settings.openai_api_key, http_client=make_httpx_client()
                )
        return self._client

    def _voyage_client(self):
        if self._client is None:
            import voyageai

            self._client = voyageai.Client(api_key=self.settings.voyage_api_key)
        return self._client

    @property
    def dim(self) -> int:
        """向量维度（建表时需要）。未知则用一次空探测确定。"""
        if self._dim is None:
            self._dim = len(self.embed(["dimension probe"])[0])
        return self._dim

    def embed(self, texts: list[str], *, input_type: str = "passage") -> list[list[float]]:
        """批量向量化（自动分批）。

        input_type 仅对非对称模型（NVIDIA/Voyage）有意义：入库文档用 "passage"，
        检索 query 用 "query"。OpenAI 模型忽略该参数。
        """
        if not texts:
            return []
        out: list[list[float]] = []
        for i in range(0, len(texts), _BATCH):
            batch = texts[i : i + _BATCH]
            out.extend(self._embed_batch(batch, input_type))
        if self._dim is None and out:
            self._dim = len(out[0])
        return out

    def _embed_batch(self, batch: list[str], input_type: str) -> list[list[float]]:
        if self.settings.embed_provider == "voyage":
            client = self._voyage_client()
            vtype = "query" if input_type == "query" else "document"
            result = client.embed(batch, model=self.settings.embed_model, input_type=vtype)
            return result.embeddings
        client = self._openai_client()
        if self.settings.embed_provider == "nvidia":
            # NVIDIA NIM 要求 input_type；truncate 防超长报错
            resp = client.embeddings.create(
                model=self.settings.embed_model,
                input=batch,
                extra_body={"input_type": input_type, "truncate": "END"},
            )
        else:
            resp = client.embeddings.create(model=self.settings.embed_model, input=batch)
        return [d.embedding for d in resp.data]
