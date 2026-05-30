"""github collector：PyGithub 取仓库 README + 关键文档文件。"""

from __future__ import annotations

import asyncio
import re

from ...config import Settings
from ...schema import Candidate, RawDoc, Source

_REPO_RE = re.compile(r"github\.com/([^/]+)/([^/#?]+)")


class GithubCollector:
    source = Source.GITHUB

    def __init__(self, settings: Settings):
        self.settings = settings

    async def collect(self, candidate: Candidate) -> RawDoc | None:
        return await asyncio.to_thread(self._collect_sync, candidate)

    def _collect_sync(self, candidate: Candidate) -> RawDoc | None:
        m = _REPO_RE.search(candidate.url)
        if not m:
            return None
        full_name = f"{m.group(1)}/{m.group(2)}"

        from github import Auth, Github

        gh = Github(auth=Auth.Token(self.settings.github_token)) if self.settings.github_token else Github()
        try:
            repo = gh.get_repo(full_name)
            parts = [f"# {repo.full_name}\n\n{repo.description or ''}"]
            try:
                readme = repo.get_readme()
                parts.append(readme.decoded_content.decode("utf-8", errors="ignore"))
            except Exception:
                pass
        except Exception:
            return None

        text = "\n\n".join(p for p in parts if p)
        if len(text) < 100:
            return None
        return RawDoc(
            source=Source.GITHUB,
            url=candidate.url,
            title=repo.full_name,
            text=text,
            subtopic=candidate.subtopic,
            meta={
                "stars": repo.stargazers_count,
                "language": repo.language or "",
                "raw_score": candidate.raw_score,
            },
        )
