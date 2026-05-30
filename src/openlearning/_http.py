"""HTTP 客户端工具：兼容本机 SOCKS 代理（如 clash 的 socks://），供 OpenAI 兼容 SDK 使用。"""

from __future__ import annotations

import os


def proxy_url() -> str | None:
    """从环境变量取代理，并把 httpx/ddgs 不认的 socks:// 规整为 socks5://。"""
    raw = (
        os.environ.get("HTTPS_PROXY")
        or os.environ.get("https_proxy")
        or os.environ.get("ALL_PROXY")
        or os.environ.get("all_proxy")
    )
    if not raw:
        return None
    if raw.startswith("socks://"):
        return "socks5://" + raw[len("socks://") :]
    return raw


def make_httpx_client():
    """返回带规整代理的 httpx.Client；无代理时返回 trust_env=False 的干净客户端，
    避免 httpx 自动读取格式不被支持的 socks:// 环境变量而报错。"""
    import httpx

    proxy = proxy_url()
    if proxy:
        return httpx.Client(proxy=proxy, timeout=60.0)
    return httpx.Client(trust_env=False, timeout=60.0)
