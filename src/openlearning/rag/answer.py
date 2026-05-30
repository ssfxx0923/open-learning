"""answer：基于检索结果用强模型作答，附来源引用。"""

from __future__ import annotations

from ..llm import LLMClient
from ..schema import RetrievedChunk

_SYSTEM = "你是该领域的资深顾问，只依据提供的资料作答，不臆造。"

_PROMPT = """根据下面的资料片段回答问题。要求：
- 只用资料中的信息，引用处用 [n] 标注片段编号；资料不足时明确说明。
- 给出可执行的结论、注意事项与避坑点。

问题：{question}

资料片段：
{context}"""


def answer_question(question: str, hits: list[RetrievedChunk], llm: LLMClient) -> str:
    """把命中块作为上下文，生成带引用编号的答案。"""
    if not hits:
        return "知识库中暂无相关资料，建议先对该方向运行 research 或补充数据源。"

    blocks = []
    for n, h in enumerate(hits, 1):
        c = h.chunk
        blocks.append(f"[{n}] (来源:{c.source.value} {c.title})\n{c.text[:1200]}")
    context = "\n\n".join(blocks)

    answer = llm.complete(
        _PROMPT.format(question=question, context=context), system=_SYSTEM, strong=True
    )

    refs = "\n".join(f"[{n}] {h.chunk.url}" for n, h in enumerate(hits, 1))
    return f"{answer}\n\n---\n来源：\n{refs}"
