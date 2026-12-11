"""agent.py 只跑一个循环。

    while 没到最大步数:
        模型看上下文 → 决定：直接回答，还是调用哪些工具（只是「说」）
        代码执行工具（真正「做」）→ 把结果放回上下文
        出错了？把错误文字还给模型，让它改参数重试

模型从不直接执行任何东西：权限、限次、确认，都在这里由代码把关。
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from . import config
from .llm import LLM, LLMError, cost_usd, get_llm
from .memory import Memory
from .prompts import system_prompt
from .skills import index_text
from .tools import LIMITS, Tool, ToolContext, ToolError, default_tools, to_text, validate_args
from .tools.question import load_roles


@dataclass
class AgentResult:
    text: str
    trace: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0})
    latency_ms: float = 0.0  # 这一轮的墙钟时间（含工具）
    model_ms: float = 0.0  # 其中花在模型上的时间（mock 模式下是按 token 数模拟的）
    steps: int = 0
    cost_usd: float = 0.0

    @property
    def tools_called(self) -> list[str]:
        return [t["tool"] for t in self.trace if t["type"] == "tool"]


class Agent:
    def __init__(self, llm: LLM | None = None, memory: Memory | None = None, tools: list[Tool] | None = None,
                 role: str = "agent_engineer", max_steps: int = 8, max_tool_retries: int = 2,
                 interviewer_name: str = "AI 面试官", is_owner: bool = True):
        self.llm = llm or get_llm()
        self.memory = memory or Memory("local")
        self.tools = {t.name: t for t in (tools if tools is not None else default_tools())}
        self.max_steps = max_steps
        self.max_tool_retries = max_tool_retries
        self.interviewer_name = interviewer_name
        self.ctx = ToolContext(memory=self.memory, llm=self.llm, is_owner=is_owner)
        self.memory.notes.setdefault("role", role)

    # ---------- prompt ----------
    def system_prompt(self) -> str:
        roles = load_roles()
        spec = roles.get(self.memory.notes.get("role")) or roles["agent_engineer"]
        return system_prompt(role_title=spec["title"], focus=spec["focus"], skills_index=index_text(),
                             notes_text=self.memory.notes_text(), interviewer_name=self.interviewer_name)

    # ---------- 工具执行：权限 → 限次 → 校验 → 执行 → 出错把文字还给模型 ----------
    def _execute(self, name: str, raw_args: str, failures: dict[str, int]) -> tuple[str, bool]:
        tool = self.tools.get(name)
        if tool is None:
            return f"ERROR: 没有叫 {name!r} 的工具。可用工具：{', '.join(self.tools)}", False
        if failures.get(name, 0) >= self.max_tool_retries:
            return f"ERROR: {name} 本轮已经失败 {failures[name]} 次，不要再调用它，直接继续面试。", False
        if tool.owner_only and not self.ctx.is_owner:
            return f"ERROR: {name} 只能读写候选人本人的数据，当前会话无权调用。", False
        if tool.confirm and name not in self.ctx.confirmed:
            return f"ERROR: {name} 有副作用，需要先请候选人确认。请先询问候选人是否同意。", False
        used = self.memory.notes.get("tool_calls", 0)
        if used >= LIMITS["tool_calls_per_session"]:
            return "ERROR: 本次面试的工具调用次数已用完，请直接给出总结。", False
        self.memory.notes["tool_calls"] = used + 1
        try:
            args = json.loads(raw_args or "{}")
        except json.JSONDecodeError as e:
            return f"ERROR: 参数不是合法 JSON（{e.msg}）。请按工具说明重新给出参数。", False
        errors = validate_args(tool.parameters, args)
        if errors:
            return "ERROR: " + "；".join(errors) + "。请修正参数后重试。", False
        try:
            return to_text(tool.fn(args, self.ctx)), True
        except ToolError as e:
            return f"ERROR: {e}", False
        except Exception as e:  # 工具里的 bug 也不能让整场面试崩掉
            return f"ERROR: 工具内部错误 {type(e).__name__}: {e}", False

    # ---------- 一轮 ----------
    def run_turn(self, user_text: str) -> AgentResult:
        t_start = time.perf_counter()
        result = AgentResult(text="")
        failures: dict[str, int] = {}
        self.memory.add({"role": "user", "content": user_text})
        schemas = [t.schema() for t in self.tools.values()]
        for step in range(1, self.max_steps + 1):
            messages = self.memory.context(self.system_prompt())
            try:
                resp = self.llm.chat(messages, tools=schemas, task="agent")
            except LLMError as e:
                result.text = f"（模型暂时不可用，请稍后再试：{e}）"
                result.trace.append({"step": step, "type": "error", "detail": str(e)})
                break
            for k in result.usage:
                result.usage[k] += resp.usage.get(k, 0)
            result.model_ms += resp.latency_ms
            result.steps = step
            if not resp.tool_calls:  # 模型决定直接回答：这一轮结束
                result.text = resp.content or ""
                self.memory.add({"role": "assistant", "content": result.text})
                result.trace.append({"step": step, "type": "answer", "ms": round(resp.latency_ms, 1)})
                break
            self.memory.add({"role": "assistant", "content": resp.content,
                             "tool_calls": [c.to_message() for c in resp.tool_calls]})
            # 一步里有多个互不依赖的工具调用：并行执行，延迟取决于最慢的那个
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=max(1, len(resp.tool_calls))) as pool:
                outputs = list(pool.map(lambda c: self._execute(c.name, c.arguments, failures), resp.tool_calls))
            for call, (text, ok) in zip(resp.tool_calls, outputs):
                if not ok:
                    failures[call.name] = failures.get(call.name, 0) + 1
                self.memory.add({"role": "tool", "tool_call_id": call.id, "content": text})
                result.trace.append({"step": step, "type": "tool", "tool": call.name, "args": call.arguments,
                                     "ok": ok, "result": text[:300],
                                     "ms": round((time.perf_counter() - t0) * 1000, 1)})
        else:
            result.text = "（这一轮想得太久了，先停在这里。请换个说法再试一次。）"
            self.memory.add({"role": "assistant", "content": result.text})
            result.trace.append({"step": self.max_steps, "type": "max_steps"})
        result.latency_ms = round((time.perf_counter() - t_start) * 1000, 1)
        result.cost_usd = cost_usd(result.usage, getattr(self.llm, "model", ""))
        self.memory.save()
        return result


def print_trace(trace: list[dict]) -> None:
    for t in trace:
        if t["type"] == "tool":
            mark = "✓" if t["ok"] else "✗"
            print(f"  [{t['step']}] {mark} {t['tool']}({t['args'][:80]}) → {t['result'][:100]}")
        else:
            print(f"  [{t['step']}] {t['type']}")


def main() -> None:
    """终端里面试一场：python -m interviewer.agent [--trace] [--role fde]"""
    import argparse

    from .tools.resume import sample_resume
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default="agent_engineer")
    ap.add_argument("--trace", action="store_true", help="打印每一步调用了什么工具")
    ap.add_argument("--resume", help="简历文件路径（默认用虚构示例简历）")
    a = ap.parse_args()
    mem = Memory("cli", store_dir=config.env("SESSION_DIR") or None)
    mem.remember("resume_text", open(a.resume, encoding="utf-8").read() if a.resume else sample_resume())
    agent = Agent(memory=mem, role=a.role)
    print(f"模型：{agent.llm.model}{'（mock）' if config.is_mock() else ''}。输入「结束」结束面试，Ctrl+C 退出。\n")
    text = "你好，我准备好了，开始面试吧。"
    while True:
        r = agent.run_turn(text)
        if a.trace:
            print_trace(r.trace)
        print(f"面试官：{r.text}\n")
        try:
            text = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue


if __name__ == "__main__":
    main()
