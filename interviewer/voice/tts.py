"""TTS：流式 + 按句合成。

用户感受到的速度取决于「第一句话」什么时候响，而不是整段话什么时候合成完：
LLM 一边流式吐字，一边凑满一句就送去合成、马上播放。

后端：
- INTERVIEWER_MOCK=1 → 生成一段很短的提示音 WAV（每句一段，长度随字数变化）
- TTS_BASE_URL      → OpenAI 兼容的 POST {TTS_BASE_URL}/audio/speech {model, input, voice, response_format}
声音用 voice 参数指定：预设「default」，或声音克隆服务返回的 voice_id。
"""

from __future__ import annotations

import io
import math
import re
import struct
import wave
from typing import Iterable, Iterator

import httpx

from .. import config

_END = re.compile(r"([。！？!?；;\n]|(?<![0-9])\.(?=\s|$))")


class TTSError(RuntimeError):
    pass


def split_sentences(text: str, max_len: int = 60) -> list[str]:
    """按句号、问号、感叹号、分号、换行切句；太长的句子在逗号处再切，免得第一句等太久。"""
    out: list[str] = []
    buf = ""
    for part in _END.split(text or ""):
        if not part:
            continue
        buf += part
        if _END.fullmatch(part):
            out.extend(_split_long(buf.strip(), max_len))
            buf = ""
    if buf.strip():
        out.extend(_split_long(buf.strip(), max_len))
    return [s for s in out if s and not _END.fullmatch(s)]


def _split_long(s: str, max_len: int) -> list[str]:
    if len(s) <= max_len:
        return [s] if s else []
    pieces, cur = [], ""
    for chunk in re.split(r"(?<=[，,、])", s):
        if cur and len(cur) + len(chunk) > max_len:
            pieces.append(cur)
            cur = ""
        cur += chunk
    return pieces + ([cur] if cur else [])


def sentences_from_stream(deltas: Iterable[str]) -> Iterator[str]:
    """把 LLM 的流式输出（一小段一小段的文字）实时拼成句子：凑满一句就 yield。"""
    buf = ""
    for d in deltas:
        buf += d
        while True:
            m = _END.search(buf)
            if not m:
                break
            sentence, buf = buf[: m.end()].strip(), buf[m.end():]
            if sentence and not _END.fullmatch(sentence):
                yield sentence
    if buf.strip():
        yield buf.strip()


def _mock_wav(text: str, sr: int = 8000) -> bytes:
    dur = min(0.08 + 0.02 * len(text), 1.5)
    n = int(sr * dur)
    freq = 330 + (sum(map(ord, text)) % 5) * 55
    frames = b"".join(struct.pack("<h", int(6000 * math.sin(2 * math.pi * freq * i / sr) *
                                            min(1, i / 200, (n - i) / 200))) for i in range(n))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(frames)
    return buf.getvalue()


def synthesize(sentence: str, voice: str | None = None) -> bytes:
    voice = voice or config.env("TTS_DEFAULT_VOICE", "default")
    if config.is_mock():
        return _mock_wav(sentence)
    base = config.env("TTS_BASE_URL")
    if not base:
        raise TTSError("没有配置 TTS_BASE_URL（或设置 INTERVIEWER_MOCK=1 用假语音）")
    r = httpx.post(f"{base.rstrip('/')}/audio/speech",
                   headers={"Authorization": f"Bearer {config.env('TTS_API_KEY', 'EMPTY')}"},
                   json={"model": config.env("TTS_MODEL", "tts-1"), "input": sentence, "voice": voice,
                         "response_format": "wav"}, timeout=60)
    if r.status_code != 200:
        raise TTSError(f"TTS 服务返回 {r.status_code}: {r.text[:200]}")
    return r.content


def stream(text_or_deltas: str | Iterable[str], voice: str | None = None) -> Iterator[tuple[str, bytes]]:
    """逐句产出 (句子, wav)。传字符串就先切句；传 LLM 的流式输出就边收边切。"""
    sentences = split_sentences(text_or_deltas) if isinstance(text_or_deltas, str) else \
        sentences_from_stream(text_or_deltas)
    for s in sentences:
        yield s, synthesize(s, voice)
