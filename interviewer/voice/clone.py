"""声音克隆：接口约定 + 调用外部服务（本仓库不包含克隆模型本身）。

两种方式：
- zero-shot：拿一段参考录音，推理时直接模仿。当场就有，像不像看运气。
- lora：用你的录音对 TTS 模型做一次小的后训练，更像，但要等。

外部服务需要实现的接口（VOICE_CLONE_URL）：
    POST /v1/voices            multipart: audio=<wav/webm>, name, mode=zero-shot|lora, consent=true
        → 200 {"voice_id": "...", "status": "ready" | "training", "eta_s": 3600}
    GET  /v1/voices/{voice_id} → 200 {"voice_id": "...", "status": "ready" | "training" | "failed", "mode": "..."}
    DELETE /v1/voices/{voice_id} → 204（用户随时可以删除自己的声音）
拿到 voice_id 后，TTS 的 voice 参数填它即可（见 tts.py）。

负责任地使用：
- 只能录本人的声音，必须勾选同意（consent=True），否则这里直接拒绝。
- 合成音频应加水印、N 天后自动删除——这些由克隆服务负责，接入前请确认对方做到了。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import httpx

from .. import config

MODES = ("zero-shot", "lora")


class CloneError(RuntimeError):
    pass


@dataclass
class Voice:
    voice_id: str
    status: str
    mode: str
    eta_s: int = 0


def _headers() -> dict:
    return {"Authorization": f"Bearer {config.env('VOICE_CLONE_API_KEY', 'EMPTY')}"}


def create_voice(audio: bytes, name: str, mode: str = "zero-shot", consent: bool = False) -> Voice:
    if not consent:
        raise CloneError("没有本人同意，不能克隆声音。请先勾选同意。")
    if mode not in MODES:
        raise CloneError(f"mode 只能是 {MODES}")
    if len(audio) < 1000:
        raise CloneError("录音太短")
    if config.is_mock():
        vid = "mock-voice-" + hashlib.sha256(audio + mode.encode()).hexdigest()[:10]
        return Voice(vid, "ready" if mode == "zero-shot" else "training", mode, 0 if mode == "zero-shot" else 3600)
    base = config.env("VOICE_CLONE_URL")
    if not base:
        raise CloneError("没有配置 VOICE_CLONE_URL：声音克隆需要外部服务（接口约定见本文件开头）")
    r = httpx.post(f"{base.rstrip('/')}/v1/voices", headers=_headers(), files={"audio": ("voice.wav", audio)},
                   data={"name": name, "mode": mode, "consent": "true"}, timeout=120)
    if r.status_code != 200:
        raise CloneError(f"克隆服务返回 {r.status_code}: {r.text[:200]}")
    d = r.json()
    return Voice(d["voice_id"], d.get("status", "training"), mode, int(d.get("eta_s", 0)))


def get_voice(voice_id: str) -> Voice:
    if config.is_mock():
        return Voice(voice_id, "ready", "lora" if voice_id.startswith("mock-voice-") else "zero-shot")
    r = httpx.get(f"{config.env('VOICE_CLONE_URL').rstrip('/')}/v1/voices/{voice_id}", headers=_headers(), timeout=30)
    if r.status_code != 200:
        raise CloneError(f"克隆服务返回 {r.status_code}")
    d = r.json()
    return Voice(d["voice_id"], d["status"], d.get("mode", ""))


def delete_voice(voice_id: str) -> None:
    if config.is_mock():
        return
    r = httpx.delete(f"{config.env('VOICE_CLONE_URL').rstrip('/')}/v1/voices/{voice_id}", headers=_headers(),
                     timeout=30)
    if r.status_code not in (200, 204, 404):
        raise CloneError(f"删除失败：{r.status_code}")
