"""把面试官变成一条能分享的链接。

    uvicorn interviewer.server:app --port 7860        # 或 python -m interviewer.server
    打开 http://localhost:7860

一条链接服务很多人，每个人分开记忆：
- 每个访客一个 session（随机、不可猜的 id），记忆存在自己的 Memory 里，互不相通。
- 分享链接 /s/<share_id> 只带「面试官配置」（岗位、名字、声音），不带分享者的任何面试数据。
- 同一个 session 一次只跑一轮（加锁）；消息、简历、音频都有大小上限；工具调用有次数上限。
"""

from __future__ import annotations

import base64
import json
import re
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config
from .agent import Agent
from .llm import get_llm
from .memory import Memory
from .tools.question import load_roles
from .tools.resume import sample_resume, scrub_pii
from .voice import asr, clone, tts

WEB = Path(__file__).resolve().parent / "web"
ID_RE = re.compile(r"^[A-Za-z0-9_-]{10,64}$")
MAX_SESSIONS = 2000
MAX_TURNS = 80
MAX_AUDIO = 10 * 1024 * 1024


@dataclass
class Share:
    share_id: str
    role: str
    interviewer_name: str
    voice: str
    created: float = field(default_factory=time.time)


@dataclass
class Session:
    memory: Memory
    role: str
    interviewer_name: str = "AI 面试官"
    voice: str = ""
    share_id: str | None = None
    turns: int = 0


class Store:
    """内存里的会话表（LRU），可选地把每个会话落盘到 SESSION_DIR。多实例部署时换成 Redis 即可。"""

    def __init__(self, session_dir: str | None):
        self.dir = Path(session_dir) if session_dir else None
        self.sessions: OrderedDict[str, Session] = OrderedDict()
        self.shares: dict[str, Share] = {}
        self.lock = threading.Lock()
        if self.dir and (self.dir / "shares.json").exists():
            for d in json.loads((self.dir / "shares.json").read_text(encoding="utf-8")):
                self.shares[d["share_id"]] = Share(**d)

    def new_session(self, role: str, name: str, voice: str, share_id: str | None) -> tuple[str, Session]:
        sid = secrets.token_urlsafe(16)
        s = Session(Memory(sid, store_dir=self.dir), role, name, voice, share_id)
        s.memory.remember("role", role)
        with self.lock:
            self.sessions[sid] = s
            while len(self.sessions) > MAX_SESSIONS:
                self.sessions.popitem(last=False)
        return sid, s

    def get(self, sid: str) -> Session:
        if not ID_RE.match(sid):
            raise HTTPException(404, "会话不存在")
        with self.lock:
            s = self.sessions.get(sid)
            if s:
                self.sessions.move_to_end(sid)
                return s
        raise HTTPException(404, "会话不存在或已过期，请刷新页面重新开始")

    def delete(self, sid: str) -> None:
        s = self.get(sid)
        with self.lock:
            self.sessions.pop(sid, None)
        if s.memory.store and s.memory.store.exists():
            s.memory.store.unlink()

    def add_share(self, share: Share) -> None:
        with self.lock:
            self.shares[share.share_id] = share
            if self.dir:
                self.dir.mkdir(parents=True, exist_ok=True)
                (self.dir / "shares.json").write_text(
                    json.dumps([asdict(x) for x in self.shares.values()], ensure_ascii=False), encoding="utf-8")


store = Store(config.env("SESSION_DIR") or None)
app = FastAPI(title="我的 AI 面试官")
app.mount("/static", StaticFiles(directory=WEB), name="static")


# ---------- 页面 ----------
@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


@app.get("/s/{share_id}")
def shared_page(share_id: str):
    if share_id not in store.shares:
        raise HTTPException(404, "分享链接不存在")
    return FileResponse(WEB / "index.html")


@app.get("/healthz")
def healthz():
    return {"ok": True, "mock": config.is_mock(), "sessions": len(store.sessions)}


@app.get("/api/config")
def api_config():
    roles = load_roles()
    return {"mock": config.is_mock(), "model": get_llm().model,
            "roles": {k: v["title"] for k, v in roles.items()},
            "default_voice": config.env("TTS_DEFAULT_VOICE", "default")}


# ---------- 会话 ----------
class NewSession(BaseModel):
    role: str = "agent_engineer"
    share_id: str | None = None


@app.post("/api/sessions")
def create_session(body: NewSession):
    roles = load_roles()
    if body.share_id:
        share = store.shares.get(body.share_id)
        if not share:
            raise HTTPException(404, "分享链接不存在")
        role, name, voice = share.role, share.interviewer_name, share.voice
    else:
        role = body.role if body.role in roles else "agent_engineer"
        name, voice = "AI 面试官", config.env("TTS_DEFAULT_VOICE", "default")
    sid, s = store.new_session(role, name, voice, body.share_id)
    return {"session_id": sid, "role": role, "role_title": roles[role]["title"], "interviewer_name": name,
            "voice": voice}


class ResumeIn(BaseModel):
    text: str = Field("", max_length=20000)
    use_sample: bool = False


@app.post("/api/sessions/{sid}/resume")
def upload_resume(sid: str, body: ResumeIn):
    s = store.get(sid)
    text = sample_resume() if body.use_sample or not body.text.strip() else body.text
    s.memory.remember("resume_text", scrub_pii(text))  # 只存在这个会话里；DELETE 会话即删除
    s.memory.save()
    return {"ok": True, "chars": len(text), "sample": body.use_sample or not body.text.strip()}


class ChatIn(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)


@app.post("/api/sessions/{sid}/chat")
def chat(sid: str, body: ChatIn):
    s = store.get(sid)
    if s.turns >= MAX_TURNS:
        raise HTTPException(429, "这场面试的轮数已达上限")
    if not s.memory.lock.acquire(timeout=1):
        raise HTTPException(409, "上一轮还没结束，请稍等")
    try:
        agent = Agent(llm=get_llm(), memory=s.memory, role=s.role, interviewer_name=s.interviewer_name)
        r = agent.run_turn(body.message)
        s.turns += 1
    finally:
        s.memory.lock.release()
    return {"reply": r.text, "trace": r.trace, "usage": r.usage, "latency_ms": r.latency_ms,
            "profile": s.memory.notes.get("profile"),
            "current_question_kind": (s.memory.notes.get("current_question") or {}).get("kind")}


@app.get("/api/sessions/{sid}/profile")
def get_profile(sid: str):
    n = store.get(sid).memory.notes
    return {"profile": n.get("profile"), "turns": [{"question": t["question"], "score": t["grade"]["score"]}
                                                   for t in n.get("turns", [])]}


@app.delete("/api/sessions/{sid}")
def delete_session(sid: str):
    store.delete(sid)
    return {"deleted": True}


# ---------- 分享 ----------
class ShareIn(BaseModel):
    session_id: str
    interviewer_name: str = Field("AI 面试官", max_length=30)


@app.post("/api/shares")
def create_share(body: ShareIn):
    s = store.get(body.session_id)  # 只有自己会话的主人才能用它生成分享链接
    pending = s.memory.notes.get("pending_voice")
    if pending:  # LoRA 克隆当晚训练：训好了就换上
        try:
            if clone.get_voice(pending).status == "ready":
                s.voice = pending
                s.memory.notes.pop("pending_voice")
        except clone.CloneError:
            pass
    # 声音取自分享者自己的会话（预设声音，或他本人克隆的 voice_id），不接受客户端随便填一个 voice
    share = Share(secrets.token_urlsafe(9), s.role, body.interviewer_name.strip() or "AI 面试官", s.voice)
    store.add_share(share)
    base = config.env("PUBLIC_BASE_URL", "http://localhost:7860").rstrip("/")
    return {"share_id": share.share_id, "url": f"{base}/s/{share.share_id}"}


@app.get("/api/shares/{share_id}")
def get_share(share_id: str):
    share = store.shares.get(share_id)
    if not share:
        raise HTTPException(404, "分享链接不存在")
    return {"role": share.role, "interviewer_name": share.interviewer_name}


# ---------- 语音 ----------
@app.post("/api/asr")
async def api_asr(audio: UploadFile = File(...)):
    data = await audio.read(MAX_AUDIO + 1)
    if len(data) > MAX_AUDIO:
        raise HTTPException(413, "音频太大（上限 10MB）")
    try:
        return {"text": asr.transcribe(data, audio.filename or "audio.webm")}
    except asr.ASRError as e:
        raise HTTPException(503, str(e)) from e


class TTSIn(BaseModel):
    session_id: str


@app.post("/api/tts")
def api_tts(body: TTSIn):
    """把这个会话里面试官最后一句话，用这个会话的声音逐句合成，返回 NDJSON：每行 {i, sentence, audio_b64}。

    只朗读面试官自己说过的话、只用会话绑定的声音——克隆的声音不能被拿去念任意文字。
    浏览器收到第一行就能开始播（按句流式）。
    """
    s = store.get(body.session_id)
    last = next((m["content"] for m in reversed(s.memory.messages)
                 if m["role"] == "assistant" and m.get("content") and not m.get("tool_calls")), None)
    if not last:
        raise HTTPException(404, "面试官还没有说话")

    def gen():
        try:
            for i, (sentence, wav) in enumerate(tts.stream(last, s.voice or None)):
                yield json.dumps({"i": i, "sentence": sentence, "audio_b64": base64.b64encode(wav).decode()},
                                 ensure_ascii=False) + "\n"
        except tts.TTSError as e:
            yield json.dumps({"error": str(e)}, ensure_ascii=False) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.post("/api/sessions/{sid}/voice")
async def api_create_voice(sid: str, audio: UploadFile = File(...), mode: str = Form("zero-shot"),
                           consent: bool = Form(False)):
    """录本人声音 → 克隆 → 绑定到这个会话。之后用这个会话生成的分享链接，面试官就用你的声音。"""
    s = store.get(sid)
    data = await audio.read(MAX_AUDIO + 1)
    if len(data) > MAX_AUDIO:
        raise HTTPException(413, "音频太大（上限 10MB）")
    try:
        v = clone.create_voice(data, name=f"session-{sid[:6]}", mode=mode, consent=consent)
    except clone.CloneError as e:
        raise HTTPException(400, str(e)) from e
    if v.status == "ready":
        s.voice = v.voice_id
    else:
        s.memory.remember("pending_voice", v.voice_id)
    return asdict(v)


def main() -> None:
    import uvicorn
    uvicorn.run(app, host=config.env("HOST", "127.0.0.1"), port=int(config.env("PORT", "7860")))


if __name__ == "__main__":
    main()
