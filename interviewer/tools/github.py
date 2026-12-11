"""③ GitHub 读取：这个工具故意留空，等你来写（约 15 行）。

目标：给一个 GitHub 用户名，返回
  - 公开仓库里，排除 fork 后最近更新的几个仓库（名字、语言、星数、最近推送时间）
  - 语言分布（每种语言有几个仓库）
  - 最近一次推送是什么时候

已经帮你准备好：
  fetch_json(path)  —— 读 GitHub REST API，例如 fetch_json("users/octo-sample/repos?sort=pushed&per_page=30")
                       mock 模式或没网时自动读 data/github_fixture.json，所以离线也能测。

写完怎么测：
  INTERVIEWER_MOCK=1 python -m interviewer.tools.github octo-sample
  然后 python -m interviewer --trace，在面试里说「我的 GitHub 是 octo-sample」，看面试官会不会调用它。
"""

from __future__ import annotations

import json
import re

import httpx

from .. import config
from ..config import DATA
from .base import Tool, ToolContext, ToolError

_USER = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")


def fetch_json(path: str):
    """GET {GITHUB_API_BASE}/{path}。只读公开数据；有 GITHUB_TOKEN 就带上（限额从 60 次/小时变 5000 次/小时）。"""
    key = path.split("?")[0]
    if config.is_mock() or config.flag("GITHUB_OFFLINE"):
        fixture = json.loads((DATA / "github_fixture.json").read_text(encoding="utf-8"))
        if key not in fixture:
            raise ToolError(f"离线样例里没有 {key}（离线模式只有 octo-sample 这个示例账号）")
        return fixture[key]
    base = config.env("GITHUB_API_BASE", "https://api.github.com").rstrip("/")
    headers = {"Accept": "application/vnd.github+json"}
    if config.env("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {config.env('GITHUB_TOKEN')}"
    r = httpx.get(f"{base}/{path}", headers=headers, timeout=15)
    if r.status_code == 404:
        raise ToolError("没有这个 GitHub 用户，请向候选人确认用户名。")
    if r.status_code == 403:
        raise ToolError("GitHub 限额用完了（匿名每小时 60 次），请稍后再试或配置 GITHUB_TOKEN。")
    r.raise_for_status()
    return r.json()


def check_username(username: str) -> str:
    username = (username or "").strip().lstrip("@")
    username = username.removeprefix("https://github.com/").strip("/")
    if not _USER.match(username):
        raise ToolError(f"`{username}` 不是合法的 GitHub 用户名")
    return username


def read_github(username: str, max_repos: int = 5) -> dict:
    username = check_username(username)
    # TODO：用 fetch_json 读取 f"users/{username}/repos?sort=pushed&per_page=30"
    #   1. 去掉 fork=True 的仓库
    #   2. 按 pushed_at 从新到旧排序，取前 max_repos 个，每个只留 name / language / stars / pushed_at
    #   3. 统计 languages：{语言: 仓库数}（language 为空的跳过）
    #   4. 返回 {"username", "repos", "languages", "last_push"}
    raise NotImplementedError("read_github 还没写完：打开 interviewer/tools/github.py，完成 TODO")


def run(args: dict, ctx: ToolContext) -> dict:
    try:
        result = read_github(args["username"], int(args.get("max_repos", 5)))
    except NotImplementedError as e:
        raise ToolError(f"{e}。这一轮先不要再调用 read_github，直接继续面试。") from e
    ctx.memory.remember("github", result)
    return result


TOOL = Tool(
    number="③",
    name="read_github",
    description=(
        "读取候选人公开的 GitHub：最近更新的仓库、语言分布、最近一次提交时间。"
        "候选人给出 GitHub 用户名或简历里有 GitHub 时调用，用来追问他真实做过的项目；只读公开数据。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "username": {"type": "string", "description": "GitHub 用户名，例如 octo-sample"},
            "max_repos": {"type": "integer", "description": "最多返回几个仓库，默认 5"},
        },
        "required": ["username"],
    },
    fn=run,
)


if __name__ == "__main__":
    import sys
    try:
        out = read_github(sys.argv[1] if len(sys.argv) > 1 else "octo-sample")
    except (NotImplementedError, ToolError) as e:
        sys.exit(f"✗ {e}")
    print(json.dumps(out, ensure_ascii=False, indent=2))
