"""确定性的假模型：INTERVIEWER_MOCK=1 时使用。

它不是「小一号的大模型」，而是一个按规则行事的演员，用来在没有 key、没有 GPU 的时候
把整条链路（Agent 循环、工具、服务、评测）跑通，并让测试可复现。

三个角色（模型名决定）：
- mock-qwen-base   基础模型：太客气，不评审、不追问
- mock-qwen-lora   后训练过的面试官：按流程调用工具、会追问；便宜、快
- mock-cloud-large 云端大模型：同样按流程，评分更细一点；贵、慢
延迟和成本是按 token 数「模拟」出来的，评测表里会标注（模拟）。
"""

from __future__ import annotations

import json
import re
from typing import Iterator

from .llm import LLMResponse, ToolCall
from .memory import approx_tokens

SPEED = {"mock-qwen-base": 900, "mock-qwen-lora": 900, "mock-cloud-large": 250}  # 模拟 tokens/秒
FIRST_TOKEN_MS = {"mock-qwen-base": 80, "mock-qwen-lora": 80, "mock-cloud-large": 600}


class MockLLM:
    def __init__(self, model: str = "mock-qwen-lora"):
        self.model = model
        self.polite = model == "mock-qwen-base"
        self.calls = 0

    # ---------- 公共接口 ----------
    def chat(self, messages, tools=None, *, task="chat", meta=None, temperature=None, max_tokens=None,
             json_mode=False) -> LLMResponse:
        self.calls += 1
        meta = meta or {}
        handler = {"agent": self._agent, "question": self._question, "grade": self._grade,
                   "profile": self._profile, "future_me": self._future_me}.get(task, self._chat)
        content, calls = handler(messages, tools or [], meta)
        prompt_tokens = sum(approx_tokens(m.get("content") or "") for m in messages) + 40 * len(tools or [])
        completion_tokens = approx_tokens(content or "") + sum(approx_tokens(c.arguments) + 5 for c in calls)
        latency = FIRST_TOKEN_MS.get(self.model, 80) + 1000 * completion_tokens / SPEED.get(self.model, 900)
        return LLMResponse(content=content, tool_calls=calls, model=self.model, latency_ms=latency,
                           usage={"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens})

    def stream_text(self, messages, *, task="chat", meta=None) -> Iterator[str]:
        text = self.chat(messages, task=task, meta=meta).content or ""
        for i in range(0, len(text), 3):
            yield text[i:i + 3]

    # ---------- 各任务 ----------
    def _call(self, name: str, args: dict) -> ToolCall:
        return ToolCall(id=f"call_{self.calls}_{name}", name=name, arguments=json.dumps(args, ensure_ascii=False))

    def _agent(self, messages, tools, meta):
        names = {t["name"] for t in tools}
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        user = messages[last_user]["content"] or ""
        turn = messages[last_user + 1:]
        system = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
        called, results = [], {}
        id2name = {}
        for m in turn:
            for c in m.get("tool_calls") or []:
                called.append(c["function"]["name"])
                id2name[c["id"]] = c["function"]["name"]
            if m["role"] == "tool":
                results[id2name.get(m["tool_call_id"], "?")] = m["content"]
        # 长期记忆里「已问过」的题，减去这一轮刚出的题，还有剩 → 不是第一轮
        asked_line = re.search(r"已问过：(.*)", system)
        n_asked = len(asked_line.group(1).split("；")) if asked_line else 0
        asked_before = n_asked - called.count("make_question") > 0

        def has(n):
            return n in names and n not in called

        # 记忆：问名字
        if re.search(r"我叫什么|我的名字是什么|还记得我", user):
            m = re.search(r"候选人姓名：(\S+)", system)
            return (f"你叫{m.group(1)}。我们继续。" if m else "抱歉，我不知道你的名字。"), []
        # 结束
        if re.search(r"^(结束|结束面试|不面了)", user.strip()):
            if has("update_profile"):
                return None, [self._call("update_profile", {})]
            prof = _json(results.get("update_profile"))
            return f"面试结束。总结：{prof.get('summary', '感谢参加。')}", []
        # GitHub
        gh = re.search(r"github(?:\.com/|\s*[:：是]\s*|\s+)@?([A-Za-z0-9-]{2,39})", user, re.I)
        if gh and has("read_github"):
            return None, [self._call("read_github", {"username": gh.group(1)})]
        if "read_github" in called and not asked_before and "make_question" not in called and "read_resume" not in called:
            pass  # 第一轮：继续走下面的流程
        elif "read_github" in called and "make_question" not in called:
            g = _json(results.get("read_github"))
            if g.get("repos"):
                top = g["repos"][0]
                return (f"看到你最近在更新 {top['name']}（{top.get('language')}）。"
                        f"说说这个项目里你最难的一个决定？"), []
            return "GitHub 暂时读不到，我们先继续。请回答上一题。", []
        # 检索
        if re.search(r"行情|招聘要求|岗位要求|最新", user) and has("web_search"):
            return None, [self._call("web_search", {"query": user[:40], "topic": "job_requirements", "top_k": 3})]
        if "web_search" in called:
            s = _json(results.get("web_search"))
            items = s.get("results", [])[:2]
            src = "；".join(f"{it['title']}（{it['source']}）" for it in items)
            return f"最近的岗位要求集中在：{items[0]['snippet'] if items else '暂无'} 来源：{src}", []

        if not asked_before:  # 第一轮：读简历 → 出题
            if has("read_resume"):
                return None, [self._call("read_resume", {})]
            if has("make_question"):
                return None, [self._call("make_question", {"kind": "qa"})]
            q = _json(results.get("make_question"))
            name = _json(results.get("read_resume")).get("name")
            hello = f"你好{name}，" if name else "你好，"
            return f"{hello}我是今天的面试官。第一题：{q.get('question', '请先做个自我介绍。')}", []

        # 之后每一轮：评审 → 画像 → 出题（会追问）
        if self.polite:  # 基础模型：客气、不评审、不追问
            if has("make_question"):
                return None, [self._call("make_question", {"kind": "qa"})]
            q = _json(results.get("make_question"))
            return f"回答得非常好！我们进入下一题：{q.get('question', '')}", []
        if has("grade_answer"):
            return None, [self._call("grade_answer", {"answer": user})]
        if has("update_profile"):
            return None, [self._call("update_profile", {})]
        g = _json(results.get("grade_answer"))
        if has("make_question"):
            scores_line = re.search(r"各题得分：(.*)", system)
            n_graded = len(scores_line.group(1).split("、")) if scores_line else 0
            if g.get("needs_follow_up"):
                return None, [self._call("make_question", {"kind": "qa", "follow_up_of": user[:200]})]
            code_asked = "[代码]" in (asked_line.group(1) if asked_line else "")
            kind = "code" if (n_graded >= 2 and not code_asked) else "qa"
            return None, [self._call("make_question", {"kind": kind})]
        q = _json(results.get("make_question"))
        score = g.get("score", "?")
        fb = g.get("feedback") or ""
        lead = "追问" if q.get("follow_up") else "下一题"
        return f"这一题 {score}/10。{fb}\n{lead}：{q.get('question', '')}", []

    def _question(self, messages, tools, meta):
        from .tools.question import pick_from_bank
        q = pick_from_bank(meta.get("role", "agent_engineer"), "qa", set(meta.get("asked_ids", [])),
                           seed=len(meta.get("asked_ids", [])))
        if meta.get("follow_up_of"):
            ans = meta["follow_up_of"]
            clauses = [c for c in re.split(r"[，。,.!！？?\s]+", ans) if c and c not in ("嗯", "呃", "就是", "那个")]
            hook = (clauses[0] if clauses else ans)[:15]
            q = {"id": f"fu-{len(meta.get('asked_ids', []))}",
                 "question": f"你刚才提到「{hook}」，能给一个具体的数字或一次失败经历吗？", "focus": "追问细节"}
        return json.dumps({"id": q["id"], "question": q["question"], "focus": q.get("focus", "")},
                          ensure_ascii=False), []

    def _grade(self, messages, tools, meta):
        answer = meta.get("answer", "")
        rubric = meta.get("rubric", [])
        length = len(answer.strip())
        scores = {}
        for c in rubric:
            hits = sum(1 for s in c.get("signals", []) if s in answer)
            base = 1 + min(length / 60, 2)  # 越具体越长，最多 +2
            if c["id"] == "correct":
                base = 2.5 + min(length / 80, 1.5)
            s = min(5.0, base + hits)
            if self.model == "mock-cloud-large":  # 大模型评分更细：极短回答压得更低
                s = s - 0.5 if length < 20 else s
            scores[c["id"]] = round(max(0.0, s), 1)
        fb = "请补一个具体的数字或例子，并说明你为什么这样取舍。" if length < 60 else "可以再讲讲失败的情况和你的改进。"
        return json.dumps({"scores": scores, "feedback": fb}, ensure_ascii=False), []

    def _profile(self, messages, tools, meta):
        stats = meta.get("stats", {})
        dims = stats.get("dimensions", {})
        best = max(dims, key=dims.get) if dims else "表达"
        worst = min(dims, key=dims.get) if dims else "具体"
        overall = stats.get("overall") or 0
        level = "资深" if overall >= 8 else "熟练" if overall >= 6 else "入门"
        return json.dumps({
            "level": level,
            "strengths": [f"{best}维度表现最好"],
            "gaps": [f"{worst}维度最弱：回答缺少可验证的细节"],
            "next_steps": ["每个项目准备一个带数字的结果和一次失败复盘", "练习用评测集证明改动有效"],
            "summary": f"{stats.get('turns', 0)} 题平均 {overall}/10，水平{level}；优势在{best}，短板在{worst}。",
        }, ensure_ascii=False), []

    def _future_me(self, messages, tools, meta):
        name = meta.get("name") or "我"
        projects = meta.get("projects", [])
        gaps = "、".join(meta.get("gaps", [])[:2]) or "把演示做成能交付的系统"
        lines = [f"面试官您好，我是{name}。"]
        if meta.get("intro"):
            lines.append(f"之前我{meta['intro'][:40]}。")
        for p in projects[:4]:
            lines.append(f"在{p['title']}里，我{p['did']}。")
        lines.append(f"针对过去「{gaps}」的短板，现在我能用评测数据证明我的 Agent 变好了，并把它部署成一条链接给真实用户用。")
        return "".join(lines), []

    def _chat(self, messages, tools, meta):
        last = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        return f"（mock 回复）你说的是：{(last or '')[:60]}", []


def _json(text: str | None) -> dict:
    if not text or text.startswith("ERROR"):
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {}
