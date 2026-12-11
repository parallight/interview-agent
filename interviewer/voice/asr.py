"""ASR：把浏览器录下的一段音频转成文字。

三种后端，按顺序选：
1. INTERVIEWER_MOCK=1 → 固定返回一句话（不读音频）
2. ASR_BASE_URL       → OpenAI 兼容的 POST {ASR_BASE_URL}/audio/transcriptions（常见的 Whisper 服务就是这个接口）
3. 本地 faster-whisper（pip install -r requirements-voice.txt；第一次会下载 WHISPER_MODEL 权重）
"""

from __future__ import annotations

import tempfile

import httpx

from .. import config

MOCK_TEXT = "我在上一家公司用检索增强做过知识库问答，召回取前二十段，再按相关分裁剪到五段。"
_whisper = None


class ASRError(RuntimeError):
    pass


def transcribe(audio: bytes, filename: str = "audio.webm", language: str = "zh") -> str:
    if not audio:
        raise ASRError("音频为空")
    if config.is_mock():
        return MOCK_TEXT
    base = config.env("ASR_BASE_URL")
    if base:
        r = httpx.post(f"{base.rstrip('/')}/audio/transcriptions",
                       headers={"Authorization": f"Bearer {config.env('ASR_API_KEY', 'EMPTY')}"},
                       files={"file": (filename, audio)},
                       data={"model": config.env("ASR_MODEL", "whisper-1"), "language": language}, timeout=60)
        if r.status_code != 200:
            raise ASRError(f"ASR 服务返回 {r.status_code}: {r.text[:200]}")
        return r.json().get("text", "").strip()
    return _local_whisper(audio, filename, language)


def _local_whisper(audio: bytes, filename: str, language: str) -> str:
    global _whisper
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:
        raise ASRError("没有配置 ASR_BASE_URL，也没有安装 faster-whisper（pip install -r requirements-voice.txt）") from e
    if _whisper is None:
        _whisper = WhisperModel(config.env("WHISPER_MODEL", "small"), device="auto", compute_type="int8")
    suffix = "." + filename.rsplit(".", 1)[-1] if "." in filename else ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix) as f:
        f.write(audio)
        f.flush()
        segments, _ = _whisper.transcribe(f.name, language=language, vad_filter=True)
        return "".join(s.text for s in segments).strip()
