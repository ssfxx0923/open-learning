"""统一 LLM 调用层：屏蔽 Anthropic / OpenAI 差异。

强模型用于方案合成与问答；廉价模型用于逐文档摘要+质量打分。
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

from pydantic import BaseModel

from .config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)
_I = TypeVar("_I")
_O = TypeVar("_O")


def parallel_map(fn: Callable[[_I], _O], items: Sequence[_I], workers: int = 6) -> list[_O]:
    """用线程池并行执行（LLM 调用是 I/O 密集，线程池即可），保持输入顺序。

    workers<=1 或单元素时退化为串行。OpenAI/httpx 同步客户端是线程安全的。
    """
    items = list(items)
    if not items:
        return []
    if workers <= 1 or len(items) == 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=min(workers, len(items))) as ex:
        return list(ex.map(fn, items))

_JSON_HINT = (
    "\n\n只输出一个 JSON 对象（不要 markdown 代码块标记、不要任何额外文字、不要复述本说明）。"
    "顶层必须且只包含这些字段："
)


def _extract_json(text: str) -> str:
    """从模型输出里抠出 JSON 对象（容忍 ```json 包裹或前后赘述）。"""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip("` \n")
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


class LLMClient:
    """统一 LLM 客户端（同步接口，内部按 provider 分发）。"""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._anthropic = None
        self._openai = None

    # ---- provider 懒加载 ----
    def _anthropic_client(self):
        if self._anthropic is None:
            from anthropic import Anthropic

            self._anthropic = Anthropic(api_key=self.settings.anthropic_api_key)
        return self._anthropic

    def _openai_client(self):
        """OpenAI 兼容客户端（覆盖 openai 与 nvidia，nvidia 走自定义 base_url）。"""
        if self._openai is None:
            from openai import OpenAI

            from ._http import make_httpx_client

            if self.settings.llm_provider == "nvidia":
                self._openai = OpenAI(
                    api_key=self.settings.nvidia_api_key,
                    base_url=self.settings.nvidia_base_url,
                    http_client=make_httpx_client(),
                )
            else:
                self._openai = OpenAI(
                    api_key=self.settings.openai_api_key, http_client=make_httpx_client()
                )
        return self._openai

    def _model(self, strong: bool) -> str:
        return self.settings.llm_strong_model if strong else self.settings.llm_cheap_model

    # ---- 公开接口 ----
    def complete(
        self,
        prompt: str,
        *,
        system: str = "",
        strong: bool = False,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> str:
        """普通文本补全。strong=True 用强模型，否则用廉价模型。瞬时错误重试 3 次。"""
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                return self._complete_once(prompt, system, strong, max_tokens, json_mode)
            except Exception as e:  # 网络抖动 / 限流 / 截断连接
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        raise last_err  # type: ignore[misc]

    def _complete_once(
        self, prompt: str, system: str, strong: bool, max_tokens: int, json_mode: bool
    ) -> str:
        model = self._model(strong)
        if self.settings.llm_provider == "anthropic":
            client = self._anthropic_client()
            resp = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system or "你是一个严谨的技术调研助手。",
                messages=[{"role": "user", "content": prompt}],
            )
            return "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        # openai / nvidia（OpenAI 兼容）
        client = self._openai_client()
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        kwargs: dict = {"model": model, "messages": messages, "max_tokens": max_tokens}
        if json_mode:
            # 强制只输出合法 JSON，杜绝模型夹带推理文字导致解析失败
            kwargs["response_format"] = {"type": "json_object"}
        resp = client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""

    def complete_json(
        self,
        prompt: str,
        *,
        schema: type[T],
        system: str = "",
        strong: bool = False,
        max_tokens: int = 4096,
    ) -> T:
        """要求模型按给定 pydantic schema 输出结构化 JSON 并解析返回。失败重试一次。"""
        # 只列字段名（不要塞 JSON Schema，否则模型会把 schema 当数据原样吐回）
        field_names = "、".join(schema.model_json_schema().get("properties", {}).keys())
        full_prompt = prompt + _JSON_HINT + field_names + "。"
        # 仅 OpenAI 兼容端点支持 response_format；Anthropic 走纯提示
        use_json_mode = self.settings.llm_provider in ("openai", "nvidia")
        last_err: Exception | None = None
        for _ in range(3):
            raw = self.complete(
                full_prompt, system=system, strong=strong, max_tokens=max_tokens,
                json_mode=use_json_mode,
            )
            try:
                return schema.model_validate(json.loads(_extract_json(raw)))
            except Exception as e:  # 截断/非法 JSON -> 重试
                last_err = e
        raise last_err  # type: ignore[misc]
