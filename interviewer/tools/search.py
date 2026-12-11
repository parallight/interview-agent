"""① 检索：让面试官知道「今天的行情」。

可插拔的 provider：
- fixture：离线样例（默认，没网也能跑）
- exa：Exa 搜索 API（EXA_API_KEY）
想换别的搜索服务？写一个 `def my_provider(query, topic, top_k) -> list[dict]`，注册到 PROVIDERS。

检索三件事：先排序（rank）、再裁剪（trim，只留摘要）、保留来源（source url）。
"""

from __future__ import annotations

import json
from typing import Callable

import httpx

from .. import config
from ..config import DATA
from .base import Tool, ToolContext, ToolError

TOPICS = ["job_requirements", "tech", "company"]


def fixture_provider(query: str, topic: str, top_k: int) -> list[dict]:
    data = json.loads((DATA / "search_fixture.json").read_text(encoding="utf-8"))
    items = data.get(topic, [])
    terms = [t for t in query.lower().replace("，", " ").split() if t]

    def score(it: dict) -> float:
        text = (it["title"] + it["snippet"]).lower()
        return it.get("score", 0) + sum(0.1 for t in terms if t in text)

    return sorted(items, key=score, reverse=True)[:top_k]


def exa_provider(query: str, topic: str, top_k: int) -> list[dict]:
    key = config.env("EXA_API_KEY")
    if not key:
        raise ToolError("没有配置 EXA_API_KEY，无法联网检索。请改用 SEARCH_PROVIDER=fixture。")
    prefix = {"job_requirements": "job requirements ", "tech": "", "company": "company "}[topic]
    r = httpx.post("https://api.exa.ai/search", headers={"x-api-key": key},
                   json={"query": prefix + query, "numResults": top_k, "contents": {"text": {"maxCharacters": 400}}},
                   timeout=20)
    if r.status_code != 200:
        raise ToolError(f"检索服务返回 {r.status_code}，请稍后重试或换个关键词。")
    return [{"title": x.get("title") or "", "url": x.get("url"), "date": (x.get("publishedDate") or "")[:10],
             "snippet": (x.get("text") or "")[:400], "score": x.get("score", 0)} for x in r.json().get("results", [])]


PROVIDERS: dict[str, Callable[[str, str, int], list[dict]]] = {"fixture": fixture_provider, "exa": exa_provider}


def run(args: dict, ctx: ToolContext) -> dict:
    query = args["query"].strip()
    topic = args.get("topic", "job_requirements")
    top_k = max(1, min(int(args.get("top_k", 3)), 8))
    provider = PROVIDERS.get(config.env("SEARCH_PROVIDER", "fixture"), fixture_provider)
    results = provider(query, topic, top_k)
    trimmed = [{"title": r["title"], "snippet": r["snippet"][:200], "source": r["url"], "date": r.get("date")}
               for r in results]
    return {"query": query, "topic": topic, "results": trimmed}


TOOL = Tool(
    number="①",
    name="web_search",
    description=(
        "检索某岗位近期的招聘要求、某项技术的最新资料或公司信息，返回带来源链接的摘要。"
        "问到岗位技能要求、行情、技术新进展时调用；不要用来查候选人本人的信息（那用 read_resume / read_github）。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "检索关键词，例如「Agent 工程师 招聘要求」"},
            "topic": {"type": "string", "enum": TOPICS, "description": "检索类别", "default": "job_requirements"},
            "top_k": {"type": "integer", "description": "返回条数，1–8", "default": 3},
        },
        "required": ["query"],
    },
    fn=run,
)
