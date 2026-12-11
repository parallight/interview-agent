"""⑤ 题目评审。两种题，两种判法：
- 代码题：跑测试用例，按通过率给分（客观、可复现）
- 问答题：大模型按 rubric.py 的评分标准逐条打分，再加权（LLM-as-judge）

安全：候选人代码在子进程里跑——空环境变量（拿不到你的 API key）、临时目录、超时、限内存。
这不是完整沙箱：公开部署时请把服务放在隔离容器里，或设 GRADER_ALLOW_CODE=0。
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

from .. import config
from .base import Tool, ToolContext, ToolError
from .question import parse_json
from .rubric import PASS_LINE, RUBRIC

RUNNER = textwrap.dedent("""
    import json, sys
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    except Exception:
        pass
    spec = json.load(open("spec.json", encoding="utf-8"))
    ns = {}
    out = []
    try:
        exec(open("answer.py", encoding="utf-8").read(), ns)
        fn = ns[spec["entry"]]
    except Exception as e:
        print(json.dumps({"error": f"{type(e).__name__}: {e}"}))
        sys.exit(0)
    for t in spec["tests"]:
        try:
            got = fn(*t["args"])
            out.append({"ok": got == t["expected"], "got": repr(got)[:200]})
        except Exception as e:
            out.append({"ok": False, "got": f"{type(e).__name__}: {e}"[:200]})
    print(json.dumps({"results": out}))
""")


def extract_code(answer: str) -> str:
    if "```" in answer:
        parts = answer.split("```")
        if len(parts) >= 3:
            code = parts[1]
            return code.split("\n", 1)[1] if code.split("\n", 1)[0].strip().isalpha() else code
    return answer


def run_code_tests(code: str, entry: str, tests: list[dict], timeout: float = 5.0) -> dict:
    if not config.flag("GRADER_ALLOW_CODE", True):
        raise ToolError("此部署关闭了代码执行（GRADER_ALLOW_CODE=0），代码题无法自动判分。")
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "answer.py").write_text(code, encoding="utf-8")
        Path(tmp, "spec.json").write_text(json.dumps({"entry": entry, "tests": tests}), encoding="utf-8")
        Path(tmp, "runner.py").write_text(RUNNER, encoding="utf-8")
        try:
            p = subprocess.run([sys.executable, "-I", "runner.py"], cwd=tmp, capture_output=True, text=True,
                               timeout=timeout, env={"PATH": "/usr/bin:/bin", "PYTHONIOENCODING": "utf-8"})
        except subprocess.TimeoutExpired:
            return {"passed": 0, "total": len(tests), "error": f"超时（>{timeout}s），可能有死循环"}
    try:
        data = json.loads(p.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return {"passed": 0, "total": len(tests), "error": (p.stderr or "无输出")[-300:]}
    if "error" in data:
        return {"passed": 0, "total": len(tests), "error": data["error"]}
    results = data["results"]
    return {"passed": sum(r["ok"] for r in results), "total": len(tests),
            "failed_examples": [r["got"] for r in results if not r["ok"]][:2]}


def weighted_score(per_criterion: dict[str, float], rubric: list[dict] = RUBRIC) -> float:
    total_w = sum(c["weight"] for c in rubric) or 1
    s = sum(c["weight"] * float(per_criterion.get(c["id"], 0)) for c in rubric) / total_w  # 0–5
    return round(s * 2, 1)  # 0–10


JUDGE_PROMPT = """你是严格的面试评审。只根据评分标准打分，不要被候选人的语气影响。
题目：{question}
候选人回答：{answer}
评分标准（每条 0–5 分）：
{rubric}
只输出 JSON：{{"scores": {{{ids}}}, "feedback": "一句具体的改进建议"}}"""


def judge_qa(question: str, answer: str, llm, rubric: list[dict] = RUBRIC) -> dict:
    rubric_text = "\n".join(f"- {c['id']}（{c['name']}）：{c['desc']}" for c in rubric)
    prompt = JUDGE_PROMPT.format(question=question, answer=answer[:2000], rubric=rubric_text,
                                 ids=", ".join(f'"{c["id"]}": 0' for c in rubric))
    resp = llm.chat([{"role": "user", "content": prompt}], task="grade", json_mode=True, temperature=0,
                    meta={"question": question, "answer": answer, "rubric": rubric})
    data = parse_json(resp.content) or {}
    raw = data.get("scores") or {}
    scores = {c["id"]: max(0.0, min(5.0, float(raw.get(c["id"], 0) or 0))) for c in rubric}
    return {"scores": scores, "score": weighted_score(scores, rubric), "feedback": data.get("feedback", "")}


def run(args: dict, ctx: ToolContext) -> dict:
    q = ctx.memory.notes.get("current_question") or {}
    question = args.get("question") or q.get("question")
    if not question:
        raise ToolError("现在没有待评审的题目：请先调用 make_question 出题。")
    answer = args["answer"]
    kind = args.get("kind") or q.get("kind", "qa")
    if kind == "code" and q.get("tests"):
        res = run_code_tests(extract_code(answer), q["entry"], q["tests"])
        score = round(10 * res["passed"] / max(res["total"], 1), 1)
        result = {"kind": "code", "score": score, **res,
                  "feedback": "全部通过" if score == 10 else "有测试没通过，请检查边界情况"}
    else:
        result = {"kind": "qa", **judge_qa(question, answer, ctx.llm)}
    result["needs_follow_up"] = result["score"] < PASS_LINE
    ctx.memory.record_turn(question=question, answer=answer, grade=result, question_meta=q)
    return result


TOOL = Tool(
    number="⑤",
    name="grade_answer",
    description=(
        "评审候选人对当前题目的回答：代码题跑测试用例，问答题按评分标准逐条打分，返回 0–10 分和改进建议。"
        "候选人每回答完一题调用一次；评分细节不要原样念给候选人。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "answer": {"type": "string", "description": "候选人的回答原文（代码题就是代码）"},
            "question": {"type": "string", "description": "题目；留空表示当前这道题"},
            "kind": {"type": "string", "enum": ["qa", "code"], "description": "题型；留空自动判断"},
        },
        "required": ["answer"],
    },
    fn=run,
    scope="write",
    owner_only=True,
)
