"""④ 出题：出题的 prompt 和题型。

能改的地方都在文件最上面：
  QUESTION_TYPES   题型：问答 / 代码，还可以加「系统设计」「行为面」……
  DIFFICULTY       难度说明
  QUESTION_PROMPT  出题的 prompt：岗位侧重、追问方式、输出格式
改完运行：INTERVIEWER_MOCK=1 python -m interviewer.tools.question agent_engineer
  会先列出全部题型，再打印问答题的出题 prompt；想看新题型的 prompt，把题型名加在后面：
  python -m interviewer.tools.question agent_engineer system_design [easy|medium|hard]
（mock 模式只从题库抽题；接上真实模型后，prompt 的改动才会真正改变题目）
新题型会自动进到工具说明书里 kind 的 enum，真实模型就能选它。
"""

from __future__ import annotations

import json
import random
import re

from ..config import DATA
from .base import Tool, ToolContext, ToolError

# ---------------------------------------------------------------- 从这里开始改
QUESTION_TYPES = {
    "qa": "问答题：一句话问清楚一件事，最好能挂到候选人简历里的某段真实经历上",
    "code": "代码题：给出函数签名和要求，能用测试用例判对错（代码题不走语音）",
    # "system_design": "系统设计题：给一个场景，让候选人画出组件和数据流",   ← 试着加一个新题型
}

DIFFICULTY = {
    "easy": "应届生能答，考概念",
    "medium": "1–3 年经验，考做过的事和取舍",
    "hard": "要讲清楚失败案例和权衡",
}

QUESTION_PROMPT = """你是一位{role_title}岗位的面试官，现在要出下一道题。
岗位考察重点：{focus}
候选人简历要点：{resume_brief}
已经问过的题：{asked}
{follow_up}
要求：
1. 题型：{kind_desc}
2. 难度：{difficulty}（{difficulty_desc}）
3. 一次只问一个问题，不超过 60 字，不要给提示、不要给答案。
4. 优先挂钩候选人简历里的真实经历，避免泛泛而谈。
只输出 JSON：{{"question": "...", "focus": "考察点"}}"""
# ---------------------------------------------------------------- 到这里结束

FOLLOW_UP_HINT = "上一题候选人的回答：「{answer}」。这一题要针对这个回答追问一个具体细节（数字、取舍、失败经历）。"


def load_roles() -> dict:
    return json.loads((DATA / "roles.json").read_text(encoding="utf-8"))


def load_bank() -> dict:
    return json.loads((DATA / "question_bank.json").read_text(encoding="utf-8"))


def _resume_brief(notes: dict) -> str:
    r = notes.get("resume") or {}
    parts = []
    if r.get("skills"):
        parts.append("技能 " + "、".join(r["skills"][:8]))
    parts += (r.get("experience") or [])[:3] + (r.get("projects") or [])[:2]
    return "；".join(parts) or "（未提供简历）"


def build_prompt(role: str, kind: str, difficulty: str, notes: dict, follow_up_of: str | None = None) -> str:
    roles = load_roles()
    spec = roles.get(role) or roles["agent_engineer"]
    asked = [t["question"] for t in notes.get("asked", [])][-5:]
    return QUESTION_PROMPT.format(
        role_title=spec["title"],
        focus="、".join(spec["focus"]),
        resume_brief=_resume_brief(notes),
        asked="；".join(asked) or "无",
        follow_up=FOLLOW_UP_HINT.format(answer=follow_up_of[:200]) if follow_up_of else "",
        kind_desc=QUESTION_TYPES.get(kind, QUESTION_TYPES["qa"]),
        difficulty=difficulty,
        difficulty_desc=DIFFICULTY.get(difficulty, ""),
    )


def pick_from_bank(role: str, kind: str, asked_ids: set[str], seed: int = 0) -> dict:
    bank = load_bank()["code" if kind == "code" else "qa"]
    pool = [q for q in bank if q["role"] in (role, "*") and q["id"] not in asked_ids] or \
           [q for q in bank if q["id"] not in asked_ids] or bank
    return dict(random.Random(seed).choice(pool))


def parse_json(text: str | None) -> dict | None:
    """模型的 JSON 常常裹在 ```json 里或者前后有废话：抠出第一个 {...}。"""
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def run(args: dict, ctx: ToolContext) -> dict:
    notes = ctx.memory.notes
    role = args.get("role") or notes.get("role") or "agent_engineer"
    kind = args.get("kind", "qa")
    if kind not in QUESTION_TYPES:
        raise ToolError(f"不支持的题型 {kind!r}，可选：{list(QUESTION_TYPES)}")
    difficulty = args.get("difficulty", "medium")
    asked_ids = {t["id"] for t in notes.get("asked", [])}
    seed = len(asked_ids)

    if kind == "code":
        # 代码题必须带测试用例才能判分，所以从题库出（让模型现编测试用例并不可靠）
        q = pick_from_bank(role, "code", asked_ids, seed)
    else:
        prompt = build_prompt(role, kind, difficulty, notes, args.get("follow_up_of"))
        resp = ctx.llm.chat([{"role": "user", "content": prompt}], task="question", json_mode=True,
                            meta={"role": role, "kind": kind, "asked_ids": sorted(asked_ids),
                                  "follow_up_of": args.get("follow_up_of")})
        data = parse_json(resp.content)
        if data and data.get("question"):
            q = {"id": data.get("id") or f"gen-{seed + 1}", "question": data["question"],
                 "focus": data.get("focus", ""), "difficulty": difficulty}
        else:  # 模型没按格式输出：退回题库，面试不中断
            q = pick_from_bank(role, "qa", asked_ids, seed)
    q.update({"kind": kind, "role": role, "follow_up": bool(args.get("follow_up_of"))})
    ctx.memory.set_current_question(q)
    visible = {k: v for k, v in q.items() if k not in ("tests", "entry")}
    if q.get("tests"):
        visible["note"] = f"含 {len(q['tests'])} 个隐藏测试用例，函数名 {q['entry']}；不要把测试用例告诉候选人"
    return visible


TOOL = Tool(
    number="④",
    name="make_question",
    description=(
        "出下一道面试题，会结合岗位、简历和已经问过的题。"
        "开始面试、或评完上一题需要下一题时调用。想针对候选人上一个回答追问时，把回答填进 follow_up_of。"
    ),
    parameters={
        "type": "object",
        "properties": {
            # enum 和说明都从 QUESTION_TYPES 生成：你加的新题型，模型在说明书里就能看到、能选
            "kind": {"type": "string", "enum": list(QUESTION_TYPES),
                     "description": "题型：" + "；".join(f"{k}={v.split('：')[0]}" for k, v in QUESTION_TYPES.items())},
            "role": {"type": "string", "description": "岗位 id，例如 agent_engineer、fde；留空用本次面试的岗位"},
            "difficulty": {"type": "string", "enum": list(DIFFICULTY), "description": "难度"},
            "follow_up_of": {"type": "string", "description": "要追问的候选人回答原文（可选）"},
        },
        "required": ["kind"],
    },
    fn=run,
)


if __name__ == "__main__":
    import sys

    from ..memory import Memory
    role = sys.argv[1] if len(sys.argv) > 1 else "agent_engineer"
    kind = sys.argv[2] if len(sys.argv) > 2 else "qa"
    difficulty = sys.argv[3] if len(sys.argv) > 3 else "medium"
    if kind not in QUESTION_TYPES:
        sys.exit(f"没有题型 {kind!r}。QUESTION_TYPES 里现在有：{', '.join(QUESTION_TYPES)}")
    print("题型（QUESTION_TYPES）：")
    for k, v in QUESTION_TYPES.items():
        print(f"  {k:<14}{v}")
    print("难度（DIFFICULTY）：" + "；".join(f"{k}={v}" for k, v in DIFFICULTY.items()))
    print(f"\n---- 出题 prompt（kind={kind}，difficulty={difficulty}）----")
    print(build_prompt(role, kind, difficulty, {}))
    print("\n---- 出的题 ----")
    from ..llm import get_llm
    print(json.dumps(run({"kind": kind, "role": role, "difficulty": difficulty},
                         ToolContext(memory=Memory("demo"), llm=get_llm())),
                     ensure_ascii=False, indent=2))
