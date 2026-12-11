"""② 简历阅读（提供）。工具的基本形态：输入一段文字 → 输出结构化 JSON。

这一步故意不用大模型：规则能做好的事，就别花 token。
"""

from __future__ import annotations

import re

from ..config import DATA
from .base import Tool, ToolContext, ToolError

SKILL_VOCAB = [
    "Python", "Java", "Go", "C++", "TypeScript", "JavaScript", "SQL", "FastAPI", "Django", "Flask", "React", "Next.js",
    "Docker", "Kubernetes", "Linux", "Git", "Redis", "MySQL", "PostgreSQL", "Elasticsearch", "Kafka",
    "PyTorch", "TensorFlow", "LangChain", "LlamaIndex", "RAG", "vLLM", "LoRA", "Prompt Engineering", "MCP",
]

_PHONE = re.compile(r"(?<!\d)(1[3-9]\d[- ]?\d{4}[- ]?\d{4})(?!\d)")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_ID = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")


def scrub_pii(text: str) -> str:
    """隐私：手机号、邮箱、身份证号在进入模型前先打码。"""
    text = _PHONE.sub("[手机号已隐藏]", text)
    text = _EMAIL.sub("[邮箱已隐藏]", text)
    return _ID.sub("[证件号已隐藏]", text)


def _section(text: str, *names: str) -> list[str]:
    """取 Markdown 里某个二级标题下面的列表项和三级标题。"""
    pattern = re.compile(r"^##\s*(%s)\s*$" % "|".join(map(re.escape, names)), re.M)
    m = pattern.search(text)
    if not m:
        return []
    body = text[m.end():]
    nxt = re.search(r"^##\s", body, re.M)
    body = body[: nxt.start()] if nxt else body
    items = []
    for line in body.splitlines():
        line = line.strip()
        if line.startswith(("- ", "* ", "### ")):
            items.append(line.lstrip("-*# ").strip())
    return items


def parse_resume(text: str) -> dict:
    if not text or not text.strip():
        raise ToolError("简历内容为空。请让候选人先粘贴简历，或使用示例简历。")
    clean = scrub_pii(text)
    name_m = re.search(r"^#\s*([^\s（(#]+)", clean, re.M)
    role_m = re.search(r"求职意向[:：]\s*(.+)", clean)
    gh_m = re.search(r"GitHub[:：]\s*(?:https?://github\.com/)?([A-Za-z0-9-]+)", clean, re.I)
    years = re.findall(r"(20\d\d)(?:\.\d+)?\s*[–-]\s*(?:至今|20\d\d)", clean)
    lower = clean.lower()
    skills = [s for s in SKILL_VOCAB if s.lower() in lower]
    return {
        "name": name_m.group(1) if name_m else None,
        "target_role": role_m.group(1).strip() if role_m else None,
        "github": gh_m.group(1) if gh_m else None,
        "skills": skills,
        "education": _section(clean, "教育", "教育经历", "Education"),
        "experience": _section(clean, "工作经历", "经历", "Experience"),
        "projects": _section(clean, "项目", "项目经历", "Projects"),
        "earliest_year": min(map(int, years)) if years else None,
        "chars": len(clean),
    }


def sample_resume() -> str:
    return (DATA / "sample_resume.md").read_text(encoding="utf-8")


def run(args: dict, ctx: ToolContext) -> dict:
    text = args.get("text") or ctx.memory.notes.get("resume_text") or ""
    if not text and args.get("use_sample"):
        text = sample_resume()
    parsed = parse_resume(text)
    ctx.memory.remember("resume", parsed)  # 长期记忆：后面的工具都能用
    if parsed.get("name"):
        ctx.memory.notes.setdefault("candidate_name", parsed["name"])  # 候选人自己说的名字优先
    return parsed


TOOL = Tool(
    number="②",
    name="read_resume",
    description=(
        "读取候选人的简历，返回结构化信息（姓名、求职意向、技能、经历、项目、GitHub 用户名）。"
        "面试开始时调用一次；候选人已上传简历时 text 留空即可。不要用它编造简历内容。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "简历原文；留空则读取本次会话已上传的简历"},
            "use_sample": {"type": "boolean", "description": "没有简历时使用课堂虚构示例简历"},
        },
        "required": [],
    },
    fn=run,
    scope="read",
    owner_only=True,
)
