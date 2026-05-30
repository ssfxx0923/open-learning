"""CLI 入口：research / query / list / status / rebuild。"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from .config import get_settings
from .paths import DATA_ROOT, DirectionPaths
from .schema import Source

app = typer.Typer(add_completion=False, help="Open-Learning：全网调研 + RAG 知识库")
console = Console()


def _parse_sources(sources: str) -> list[Source]:
    out = []
    for s in sources.split(","):
        s = s.strip().lower()
        if not s:
            continue
        try:
            out.append(Source(s))
        except ValueError:
            console.print(f"[yellow]忽略未知数据源: {s}[/yellow]")
    return out or [Source.WEB]


@app.command()
def research(
    direction: str = typer.Argument(..., help="调研方向，如「量化投资系统」"),
    sources: str = typer.Option("web", help="数据源，逗号分隔：web,github,scholar,video"),
    max_docs: int = typer.Option(None, help="每源最大抓取文档数（覆盖配置）"),
):
    """调研一个方向：制定计划 -> 爬取 -> 清洗 -> 总结 -> 建库 -> 生成报告。"""
    from .pipeline.runner import run_research

    src_list = _parse_sources(sources)
    console.print(f"[bold cyan]调研方向：[/bold cyan]{direction}  来源：{[s.value for s in src_list]}")
    with console.status("迭代调研中（计划→多轮采集→质量门槛→深度综合→建库）..."):
        manifest = run_research(direction, src_list, get_settings(), max_docs)
    paths = DirectionPaths(direction)
    rounds = manifest.get("rounds", [])
    console.print(
        f"[green]完成[/green] | 轮次 {len(rounds)} | 合格源 {manifest.get('qualified',0)} 篇 "
        f"| 子主题笔记 {len(manifest.get('notes',[]))} 篇 | 入库块 {manifest.get('chunks',0)}"
    )
    cov = manifest.get("coverage", {})
    if cov.get("uncovered"):
        console.print(f"[yellow]资料仍不足的子主题：{cov['uncovered']}[/yellow]")
    console.print(f"知识库：{paths.kb}/  （总览 overview.md + 各子主题笔记）")


@app.command()
def query(
    direction: str = typer.Argument(..., help="已建库的方向"),
    question: str = typer.Argument(..., help="问题"),
    top_k: int = typer.Option(8, help="检索命中块数"),
):
    """对方向知识库提问。"""
    from .embed import Embedder
    from .llm import LLMClient
    from .rag.answer import answer_question
    from .rag.retriever import Retriever

    paths = DirectionPaths(direction)
    if not paths.lancedb.exists():
        console.print(f"[red]方向「{direction}」尚无知识库，请先运行 research[/red]")
        raise typer.Exit(1)

    settings = get_settings()
    retriever = Retriever(paths.lancedb, Embedder(settings))
    hits = retriever.search(question, top_k=top_k)
    answer = answer_question(question, hits, LLMClient(settings))
    console.print(answer)


@app.command("list")
def list_directions():
    """列出已有的方向知识库。"""
    if not DATA_ROOT.exists():
        console.print("（暂无任何方向）")
        return
    table = Table("方向", "合格源", "笔记", "入库块", "知识库")
    import json

    for d in sorted(DATA_ROOT.iterdir()):
        if not d.is_dir():
            continue
        mf = d / "manifest.json"
        info = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
        table.add_row(
            info.get("direction", d.name),
            str(info.get("qualified", "-")),
            str(len(info.get("notes", []))),
            str(info.get("chunks", "-")),
            "✓" if (d / "kb" / "overview.md").exists() else "-",
        )
    console.print(table)


@app.command()
def status(direction: str = typer.Argument(..., help="方向")):
    """查看某方向各阶段进度（读 manifest.json）。"""
    import json

    paths = DirectionPaths(direction)
    if not paths.manifest.exists():
        console.print(f"[red]无 manifest，方向「{direction}」尚未调研[/red]")
        raise typer.Exit(1)
    info = json.loads(paths.manifest.read_text(encoding="utf-8"))
    console.print(f"[bold]{direction}[/bold]  更新于 {info.get('updated_at','?')}")
    table = Table("阶段", "完成时间")
    for stage, ts in info.get("stages", {}).items():
        table.add_row(stage, ts)
    console.print(table)
    console.print(
        f"合格源 {info.get('qualified','-')} | 子主题笔记 {len(info.get('notes',[]))} | 块 {info.get('chunks','-')}"
    )

    rounds = info.get("rounds", [])
    if rounds:
        rt = Table("轮", "采集", "合格")
        for r in rounds:
            rt.add_row(str(r.get("round")), str(r.get("collected")), str(r.get("qualified")))
        console.print(rt)

    cov = info.get("coverage", {})
    if cov:
        console.print(f"每子主题合格源数：{cov.get('per_subtopic', {})}")
        if cov.get("uncovered"):
            console.print(f"[yellow]资料不足：{cov['uncovered']}[/yellow]")


@app.command()
def rebuild(
    direction: str = typer.Argument(..., help="方向"),
    stage: str = typer.Option("synthesize", help="重跑起点：synthesize|store（复用已抓取的 raw）"),
):
    """从指定阶段重跑（复用 data/<方向>/raw 下已抓取的合格资料，不重新爬取）。"""
    from .pipeline.runner import run_research

    console.print(f"[cyan]从阶段 {stage} 重跑「{direction}」[/cyan]")
    with console.status("重跑中..."):
        run_research(direction, [Source.WEB], get_settings(), from_stage=stage)
    console.print("[green]完成[/green]")


@app.command()
def show(
    direction: str = typer.Argument(..., help="方向"),
    subtopic: str = typer.Option(None, help="指定子主题则打印该笔记，否则打印 overview"),
):
    """打印知识库内容（overview 或某子主题深度笔记）。"""
    from rich.markdown import Markdown

    paths = DirectionPaths(direction)
    target = paths.note(subtopic) if subtopic else paths.overview
    if not target.exists():
        console.print(f"[red]不存在：{target}[/red]")
        raise typer.Exit(1)
    console.print(Markdown(target.read_text(encoding="utf-8")))


if __name__ == "__main__":
    app()
