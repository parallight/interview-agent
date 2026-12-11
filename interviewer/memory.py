"""记忆：短期 = 这场对话的上下文；长期 = 按会话存下来的笔记。

- 短期上下文是一份预算：超出 max_context_tokens 时，从最早的一轮开始整轮丢掉
  （整轮丢，才不会出现「工具结果还在、发起调用的那条消息没了」的坏上下文）。
- 长期笔记（notes）每轮都会压缩成几行文字放进 system prompt，所以丢掉旧对话也不会忘记你叫什么。
- 每个会话一份笔记：同一条分享链接服务很多人，每个人的记忆互不相通。
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path


def approx_tokens(text: str) -> int:
    """粗估 token 数：中文约 1 字 1 token，其他约 4 字符 1 token。够用来做预算。"""
    if not text:
        return 0
    cjk = len(re.findall(r"[一-鿿]", text))
    return cjk + max(0, len(text) - cjk) // 4 + 1


def message_tokens(m: dict) -> int:
    n = approx_tokens(m.get("content") or "")
    for c in m.get("tool_calls") or []:
        n += approx_tokens(c["function"]["name"] + c["function"]["arguments"])
    return n + 4


_NAME = re.compile(r"(?:我叫|我的名字是)\s*([一-鿿A-Za-z]{2,12}?)(?:[，。,.!！\s]|$)")


class Memory:
    def __init__(self, session_id: str, store_dir: str | Path | None = None, max_context_tokens: int = 6000):
        self.session_id = session_id
        self.store = Path(store_dir) / f"{session_id}.json" if store_dir else None
        self.max_context_tokens = max_context_tokens
        self.messages: list[dict] = []
        self.notes: dict = {"asked": [], "turns": []}
        self.lock = threading.Lock()  # 同一个会话一次只跑一轮
        if self.store and self.store.exists():
            data = json.loads(self.store.read_text(encoding="utf-8"))
            self.messages, self.notes = data.get("messages", []), data.get("notes", self.notes)

    # ---------- 短期 ----------
    def add(self, message: dict) -> None:
        self.messages.append(message)
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            self._extract_facts(message["content"])

    def _turn_starts(self) -> list[int]:
        return [i for i, m in enumerate(self.messages) if m["role"] == "user"]

    def context(self, system_prompt: str) -> list[dict]:
        """system + 尽量多的最近几轮，总量不超过预算；最后一轮永远保留。"""
        budget = self.max_context_tokens - approx_tokens(system_prompt)
        starts = self._turn_starts()
        keep_from = starts[-1] if starts else 0
        for s in reversed(starts[:-1]):
            if sum(message_tokens(m) for m in self.messages[s:]) > budget:
                break
            keep_from = s
        return [{"role": "system", "content": system_prompt}] + self.messages[keep_from:]

    # ---------- 长期 ----------
    def remember(self, key: str, value) -> None:
        self.notes[key] = value

    def _extract_facts(self, text: str) -> None:
        m = _NAME.search(text)
        if m and not self.notes.get("candidate_name"):
            self.notes["candidate_name"] = m.group(1)

    def set_current_question(self, q: dict) -> None:
        self.notes["current_question"] = q
        self.notes.setdefault("asked", []).append({"id": q.get("id"), "question": q.get("question"),
                                                   "kind": q.get("kind")})

    def record_turn(self, question: str, answer: str, grade: dict, question_meta: dict | None = None) -> None:
        self.notes.setdefault("turns", []).append({"question": question, "answer": answer[:1000], "grade": grade,
                                                   "question_id": (question_meta or {}).get("id")})

    def notes_text(self) -> str:
        n = self.notes
        lines = []
        if n.get("candidate_name"):
            lines.append(f"候选人姓名：{n['candidate_name']}")
        if n.get("role"):
            lines.append(f"面试岗位：{n['role']}")
        r = n.get("resume")
        if r:
            lines.append(f"简历：技能 {'、'.join(r.get('skills', [])[:10])}；项目 {'；'.join(r.get('projects', [])[:3])}")
        if n.get("github"):
            g = n["github"]
            lines.append(f"GitHub：{g.get('username')}，语言 {g.get('languages')}，最近推送 {g.get('last_push')}")
        if n.get("asked"):
            lines.append("已问过：" + "；".join(("[代码]" if a.get("kind") == "code" else "") + (a.get("question") or "")[:30]
                                            for a in n["asked"][-6:]))
        if n.get("turns"):
            lines.append("各题得分：" + "、".join(str(t["grade"]["score"]) for t in n["turns"][-10:]))
        cq = n.get("current_question")
        if cq:
            lines.append(f"当前题目（{cq.get('kind')}）：{cq.get('question')}")
        p = n.get("profile")
        if p and p.get("summary"):
            lines.append(f"能力画像：{p['summary']}")
        return "\n".join(lines) or "（暂无）"

    def save(self) -> None:
        if not self.store:
            return
        self.store.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.store.with_suffix(".tmp")
        tmp.write_text(json.dumps({"messages": self.messages, "notes": self.notes}, ensure_ascii=False),
                       encoding="utf-8")
        tmp.replace(self.store)
