"""Skills：索引常驻，用到再加载。

skills/ 下每个 .md 是一个技能，开头两行是：
    name: follow-up
    summary: 一句话说明什么时候用
system prompt 里只放「名字 + 一句话」的索引；模型需要时调用 load_skill(name) 拿全文。
技能上百个时，先用 retrieve(query) 检索出 top-k 再放进索引。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from ..tools.base import Tool, ToolContext, ToolError

SKILL_DIR = Path(__file__).resolve().parent


@dataclass
class Skill:
    name: str
    summary: str
    body: str


def load_all(directory: Path = SKILL_DIR) -> dict[str, Skill]:
    skills = {}
    for f in sorted(directory.glob("*.md")):
        text = f.read_text(encoding="utf-8")
        name = re.search(r"^name:\s*(.+)$", text, re.M)
        summary = re.search(r"^summary:\s*(.+)$", text, re.M)
        n = name.group(1).strip() if name else f.stem
        skills[n] = Skill(n, summary.group(1).strip() if summary else "", text)
    return skills


def index_text(skills: dict[str, Skill] | None = None) -> str:
    skills = skills if skills is not None else load_all()
    return "\n".join(f"- {s.name}: {s.summary}" for s in skills.values())


def retrieve(query: str, k: int = 3, skills: dict[str, Skill] | None = None) -> list[Skill]:
    """最朴素的检索：按字符重叠打分。换成向量检索也是同一个接口。"""
    skills = skills if skills is not None else load_all()
    q = set(query.lower())
    scored = sorted(skills.values(), key=lambda s: len(q & set((s.name + s.summary).lower())), reverse=True)
    return scored[:k]


def run(args: dict, ctx: ToolContext) -> str:
    skills = load_all()
    name = args["name"]
    if name not in skills:
        raise ToolError(f"没有叫 {name!r} 的技能。可用：{', '.join(skills)}")
    return skills[name].body


TOOL = Tool(
    number="",
    name="load_skill",
    description="加载一个技能的全文（技能索引见 system prompt）。需要某种面试技巧的具体做法时调用。",
    parameters={"type": "object", "properties": {"name": {"type": "string", "description": "技能名"}},
                "required": ["name"]},
    fn=run,
)
