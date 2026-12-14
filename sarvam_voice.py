"""
Sarvam voice helpers — sunna (speech-to-text) aur bolna (text-to-speech).

Sarvam API key chahiye: https://dashboard.sarvam.ai (API keys section).
Is module me sirf API calls hain, UI nahi — isliye isko alag file me rakha hai
taaki bina app khole test kiya ja sake.
"""

from __future__ import annotations

import array
import base64
import io
import sys
import time
import wave

import requests

SARVAM_BASE = "https://api.sarvam.ai"

STT_MODEL = "saaras:v4"
TTS_MODEL = "bulbul:v3"
DEFAULT_SPEAKER = "shubh"

# REST STT ki hard limit 30 second hai, isliye 25 second ke tukdon me todte hain.
CHUNK_SECONDS = 25.0
MAX_TTS_CHARS = 2000  # API limit 2500, thoda margin

# bulbul:v3 in 11 languages ko support karta hai
TTS_LANGUAGES = {
    "hi-IN": "Hindi",
    "en-IN": "English (India)",
    "bn-IN": "Bengali",
    "gu-IN": "Gujarati",
    "kn-IN": "Kannada",
    "ml-IN": "Malayalam",
    "mr-IN": "Marathi",
    "od-IN": "Odia",
    "pa-IN": "Punjabi",
    "ta-IN": "Tamil",
    "te-IN": "Telugu",
}


class VoiceError(RuntimeError):
    """Sarvam ki taraf se aayi galti, seedha UI me dikhane layak message ke saath."""


def _headers(api_key: str) -> dict:
    key = (api_key or "").strip()
    return {"api-subscription-key": key} if key else {}


def _error(resp: requests.Response, what: str) -> VoiceError:
    try:
        body = resp.json()
        err = body.get("error") if isinstance(body, dict) else None
        err = err if isinstance(err, dict) else {}
    except ValueError:
        err = {}
    code = err.get("code") or ""
    msg = err.get("message") or resp.text[:400]
    rid = err.get("request_id")
    text = f"Sarvam {what} error {resp.status_code}" + (f" ({code})" if code else "") + f": {msg}"
    if rid:
        text += f" [request_id {rid}]"
    if resp.status_code == 403:
        text += " — API key check karo (dashboard.sarvam.ai)."
    elif resp.status_code == 402:
        text += " — account me credits khatam hain."
    elif resp.status_code == 429:
        text += " — rate limit, thodi der baad try karo."
    return VoiceError(text)


def _request(method: str, path: str, api_key: str, *, json_body=None, files=None, data=None,
             timeout: float = 120) -> requests.Response:
    """Sarvam ko call karo; 429/5xx par do baar retry. Fail par VoiceError."""
    url = SARVAM_BASE + path
    last: Exception | None = None
    for attempt in range(3):
        if files:  # retry se pehle file handle rewind
            for item in files.values():
                handle = item[1] if isinstance(item, tuple) else item
                if hasattr(handle, "seek"):
                    handle.seek(0)
        try:
            resp = requests.request(method, url, headers=_headers(api_key),
                                    json=json_body, files=files, data=data, timeout=timeout)
        except requests.RequestException as e:
            last = VoiceError(f"Sarvam tak nahi pahunch paya ({url}): {e}")
            time.sleep(1.5 * (attempt + 1))
            continue
        if resp.status_code < 300:
            return resp
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
            time.sleep(1.5 * (attempt + 1))
            continue
        raise _error(resp, path.strip("/").split("/")[0])
    raise last or VoiceError("Sarvam call fail ho gaya")


# ------------------------------------------------------------------ STT
def _split_wav(data: bytes, max_seconds: float = CHUNK_SECONDS) -> list[bytes]:
    """WAV ko chhote tukdon me todo (mono int16 me convert karke).

    Jo bhi parse na ho, use jaisa hai waisa hi bhej dete hain.
    """
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            nch, sw, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
            raw = w.readframes(w.getnframes())
    except (wave.Error, EOFError):
        return [data]

    if sw != 2 or rate <= 0 or not raw:
        return [data]

    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder == "big":
        samples.byteswap()
    if nch > 1:
        samples = array.array("h", samples[::nch])

    if len(samples) / rate <= max_seconds:
        return [data]

    step = int(rate * max_seconds)
    chunks = []
    for i in range(0, len(samples), step):
        seg = samples[i:i + step]
        buf = io.BytesIO()
        with wave.open(buf, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(rate)
            out.writeframes(seg.tobytes())
        chunks.append(buf.getvalue())
    return chunks


def transcribe(audio_bytes: bytes, api_key: str, language_code: str = "unknown",
               mode: str = "transcribe") -> dict:
    """Audio → text. {"transcript": str, "language_code": str, "chunks": int}"""
    if not audio_bytes:
        raise VoiceError("Recording khali hai — dobara bol ke dekho.")

    parts = _split_wav(audio_bytes)
    texts, detected = [], ""
    for part in parts:
        data = {"model": STT_MODEL, "mode": mode}
        if language_code and language_code != "unknown":
            data["language_code"] = language_code
        resp = _request("POST", "/speech-to-text", api_key,
                        files={"file": ("audio.wav", part, "audio/wav")}, data=data)
        body = resp.json()
        texts.append((body.get("transcript") or "").strip())
        if not detected:
            detected = body.get("language_code") or ""

    transcript = " ".join(t for t in texts if t).strip()
    if not transcript:
        raise VoiceError("Audio me baat samajh nahi aayi (khaali ya shor). Dobara try karo.")
    return {"transcript": transcript, "language_code": detected, "chunks": len(parts)}


# ------------------------------------------------------------------ TTS
def _split_text(text: str, limit: int = MAX_TTS_CHARS) -> list[str]:
    """Text ko sentence ke kinaron se todo, limit se chhote tukdon me."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return [text] if text else []

    pieces, buf = [], ""
    for sentence in text.replace("।", ". ").replace("|", ". ").split(". "):
        sentence = sentence.strip()
        if not sentence:
            continue
        sentence += ". "
        if len(buf) + len(sentence) > limit:
            if buf:
                pieces.append(buf.strip())
            while len(sentence) > limit:  # bahut lamba single sentence
                pieces.append(sentence[:limit].strip())
                sentence = sentence[limit:]
            buf = sentence
        else:
            buf += sentence
    if buf.strip():
        pieces.append(buf.strip())
    return pieces


def speak(text: str, api_key: str, language_code: str = "hi-IN",
          speaker: str = DEFAULT_SPEAKER, model: str = TTS_MODEL,
          pace: float = 1.0) -> bytes:
    """Text → mp3 bytes. Text ke andar markdown hata kar bolta hai."""
    clean = _strip_markdown(text)
    if not clean:
        raise VoiceError("Bolne ke liye text khali hai.")
    if language_code not in TTS_LANGUAGES:
        raise VoiceError(f"Yeh language voice ke liye support nahi: {language_code}")

    audio = b""
    for chunk in _split_text(clean):
        body = {
            "text": chunk,
            "language_code": language_code,
            "model": model,
            "speaker": speaker,
            "pace": pace,
            "output_audio_codec": "mp3",
            "speech_sample_rate": 22050,
        }
        resp = _request("POST", "/text-to-speech", api_key, json_body=body, timeout=180)
        data = resp.json()
        for b64 in data.get("audios") or []:
            audio += base64.b64decode(b64)
    if not audio:
        raise VoiceError("Sarvam ne khali audio bheja.")
    return audio


def _strip_markdown(text: str) -> str:
    """Bold/heading/code jaise markdown chinno ko hata do, warna TTS unhe bolta hai."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("```"):
            continue
        for token in ("**", "__", "`", "#", "*"):
            line = line.replace(token, "")
        if line.startswith(("- ", "* ")):
            line = line[2:]
        out.append(line)
    return " ".join(out).strip()
