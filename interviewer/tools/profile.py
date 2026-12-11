"""⑥ 能力分析：记忆 + 多轮汇总。

每评完一题，把这一轮的分数累积进长期记忆；再让模型把多轮证据汇总成一份能力画像。
这份画像就是「背景分析报告」的素材。
"""

from __future__ import annotations

from collections import defaultdict

from .base import Tool, ToolContext
from .question import parse_json
from .rubric import RUBRIC

PROFILE_PROMPT = """根据下面几轮面试记录，写候选人的能力画像。只依据记录里的证据，不要编造。
岗位：{role}
简历技能：{skills}
各轮记录：
{turns}
各维度平均分（0–5）：{dims}
只输出 JSON：{{"level": "入门/熟练/资深", "strengths": ["..."], "gaps": ["..."], "next_steps": ["..."], "summary": "两句话"}}"""


def aggregate(turns: list[dict]) -> dict:
    dims: dict[str, list[float]] = defaultdict(list)
    code_scores, overall = [], []
    for t in turns:
        g = t["grade"]
        overall.append(g["score"])
        if g.get("kind") == "code":
            code_scores.append(g["score"])
        for k, v in (g.get("scores") or {}).items():
            dims[k].append(v)
    avg = {k: round(sum(v) / len(v), 2) for k, v in dims.items()}
    return {
        "turns": len(turns),
        "overall": round(sum(overall) / len(overall), 1) if overall else None,
        "dimensions": {c["name"]: avg[c["id"]] for c in RUBRIC if c["id"] in avg},
        "code": round(sum(code_scores) / len(code_scores), 1) if code_scores else None,
    }


def run(args: dict, ctx: ToolContext) -> dict:
    notes = ctx.memory.notes
    turns = notes.get("turns", [])
    stats = aggregate(turns)
    if not turns:
        return {"stats": stats, "note": "还没有评过分的回答，先出题、评审后再汇总。"}
    lines = "\n".join(f"- 题：{t['question'][:60]} | 答：{t['answer'][:80]} | {t['grade']['score']}/10" for t in turns[-8:])
    prompt = PROFILE_PROMPT.format(role=notes.get("role", "agent_engineer"),
                                   skills="、".join((notes.get("resume") or {}).get("skills", [])) or "未知",
                                   turns=lines, dims=stats["dimensions"])
    resp = ctx.llm.chat([{"role": "user", "content": prompt}], task="profile", json_mode=True, temperature=0,
                        meta={"stats": stats, "turns": turns, "notes": notes})
    summary = parse_json(resp.content) or {"summary": (resp.content or "")[:300]}
    profile = {"stats": stats, **summary}
    ctx.memory.remember("profile", profile)
    return profile


TOOL = Tool(
    number="⑥",
    name="update_profile",
    description=(
        "汇总到目前为止所有已评分的回答，更新候选人的能力画像（优势、差距、下一步建议）。"
        "每评审完一题后调用一次；面试结束时调用一次生成最终报告。"
    ),
    parameters={"type": "object", "properties": {}, "required": []},
    fn=run,
    scope="write",
    owner_only=True,
)
