"""配置加载：从 .env / 环境变量读取，构造全局 Settings。"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """全局配置。字段名对应 .env 中的大写键（大小写不敏感）。"""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    # ----- 模型 -----
    llm_provider: str = "anthropic"  # anthropic | openai | nvidia
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    llm_strong_model: str = "claude-opus-4-8"
    llm_cheap_model: str = "claude-haiku-4-5-20251001"

    embed_provider: str = "openai"  # openai | voyage | nvidia
    embed_model: str = "text-embedding-3-small"
    voyage_api_key: str = ""

    # NVIDIA（OpenAI 兼容端点；LLM 与 embedding 共用）
    nvidia_api_key: str = ""
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"

    # ----- 搜索 -----
    search_provider: str = "tavily"  # tavily | duckduckgo
    tavily_api_key: str = ""
    serpapi_api_key: str = ""

    # ----- 数据源凭据 -----
    github_token: str = ""
    bilibili_sessdata: str = ""

    # ----- 预算 / 停止条件 -----
    max_docs_per_source: int = 15
    max_total_docs: int = 120          # 迭代多轮，总量上限放宽
    quality_threshold: int = 3
    target_per_subtopic: int = 5       # 每个子主题期望的合格源数
    max_rounds: int = 3                # 迭代补全最大轮数
    llm_concurrency: int = 6           # LLM 调用并发数（打分/综合并行，防限流上限）


@lru_cache
def get_settings() -> Settings:
    """单例配置（缓存）。"""
    return Settings()
