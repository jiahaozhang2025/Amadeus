"""Local patch: Kurisu replies in Chinese/English, speaks Japanese.

When AMADEUS_SPOKEN_TRANSLATION is on:
- the chat model is told to answer in the user's own language (Chinese or
  English) instead of Japanese (see llm/prompts.py);
- each finished sentence is translated into spoken Japanese before it is
  queued for TTS (see core/chat_runtime.py);
- the original sentence is stored as that Japanese line's "translation", so
  bilingual captions show the spoken Japanese plus the original text without a
  second translation call.

Chat bubbles, history and memory keep the original Chinese/English text.

Settings (.env):
  AMADEUS_SPOKEN_TRANSLATION=1
  AMADEUS_SPOKEN_TRANSLATION_PROVIDER=openai | local   (openai = OPENAI_* settings, e.g. Grok)
  AMADEUS_SPOKEN_TRANSLATION_MODEL=      (optional override)
  AMADEUS_SPOKEN_TRANSLATION_TIMEOUT=8
"""

from __future__ import annotations

import logging
import os
import re

logger = logging.getLogger(__name__)

_TRUE = {"1", "true", "yes", "on"}
_KANA = re.compile(r"[぀-ヿㇰ-ㇿ]")
_CJK_OR_LATIN = re.compile(r"[㐀-鿿A-Za-z]")
_client = None
_client_key: tuple[str, str] | None = None

_SYSTEM = (
    "You translate lines spoken by Makise Kurisu (Steins;Gate) into natural spoken Japanese "
    "for her voice actor to read aloud. Use Kurisu's casual, slightly tsundere feminine "
    "speech (e.g. ～わ, ～よ, ～じゃない, ～でしょ), as she would say it to a close friend. "
    "Keep the meaning, tone and any names. Write numbers, English words and symbols the way "
    "they would be read aloud in Japanese. Output only the Japanese line, with no quotes, "
    "romaji, notes or explanations."
)


def enabled() -> bool:
    return str(os.environ.get("AMADEUS_SPOKEN_TRANSLATION", "")).strip().lower() in _TRUE


def needs_translation(text: str) -> bool:
    value = str(text or "").strip()
    return bool(value) and not _KANA.search(value) and bool(_CJK_OR_LATIN.search(value))


def _endpoint() -> tuple[str, str, str, dict]:
    from config import settings

    provider = str(os.environ.get("AMADEUS_SPOKEN_TRANSLATION_PROVIDER", "openai")).strip().lower()
    override = str(os.environ.get("AMADEUS_SPOKEN_TRANSLATION_MODEL", "")).strip()
    if provider == "local":
        base = str(os.environ.get("OLLAMA_OPENAI_BASE_URL", "http://127.0.0.1:11434/v1"))
        model = override or str(getattr(settings, "LOCAL_LLM_MODEL", ""))
        # Qwen3.5 thinks by default; Ollama's OpenAI endpoint accepts reasoning_effort.
        return base, "ollama", model, {"reasoning_effort": "none"}
    return (
        str(getattr(settings, "OPENAI_BASE_URL", "")),
        str(getattr(settings, "OPENAI_API_KEY", "")),
        override or str(getattr(settings, "OPENAI_MODEL_NAME", "")),
        {},
    )


def _get_client(base_url: str, api_key: str):
    global _client, _client_key
    if _client is None or _client_key != (base_url, api_key):
        from openai import AsyncOpenAI

        _client = AsyncOpenAI(base_url=base_url, api_key=api_key or "none")
        _client_key = (base_url, api_key)
    return _client


_turn_context: dict[str, list[tuple[str, str]]] = {}


def _user_content(source: str, turn_id: str) -> str:
    earlier = _turn_context.get(turn_id, []) if turn_id else []
    if not earlier:
        # Never send the bare line: a question would be answered instead of translated.
        return f"Translate this line (do not answer it):\n{source}"
    lines = "\n".join(f"{src} => {ja}" for src, ja in earlier[-6:])
    return (
        "Earlier pieces of this same reply, already spoken (original => Japanese):\n"
        f"{lines}\n\n"
        "Translate ONLY the next piece below so it continues naturally from the Japanese above. "
        "Do not repeat earlier pieces. If the piece ends mid-sentence (with a comma or 、), "
        "end your Japanese mid-sentence too, without sentence-final particles.\n\n"
        f"Next piece:\n{source}"
    )


def _remember(turn_id: str, source: str, japanese: str) -> None:
    if not turn_id:
        return
    _turn_context.setdefault(turn_id, []).append((source, japanese))
    while len(_turn_context) > 20:
        _turn_context.pop(next(iter(_turn_context)))


async def to_japanese(text: str, turn_id: str = "") -> str:
    """Return spoken Japanese for one sentence; on any failure return the input."""

    source = str(text or "").strip()
    if not needs_translation(source):
        return source
    base_url, api_key, model, extra = _endpoint()
    if not base_url or not model:
        logger.warning("[SpokenTranslation] no translation endpoint configured")
        return source
    try:
        timeout = float(os.environ.get("AMADEUS_SPOKEN_TRANSLATION_TIMEOUT", "8"))
    except ValueError:
        timeout = 8.0
    try:
        response = await _get_client(base_url, api_key).chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": _SYSTEM}, {"role": "user", "content": _user_content(source, turn_id)}],
            temperature=0.3,
            max_tokens=300,
            timeout=timeout,
            **extra,
        )
        result = str(response.choices[0].message.content or "").strip()
        result = re.sub(r"<think>.*?</think>", "", result, flags=re.S).strip().strip("「」\"'")
        # The model sometimes re-sends the previous piece's Japanese before the new
        # one (seen with Grok, 2026-12-01), which made the voice say it twice.
        for _src, earlier_ja in reversed(_turn_context.get(turn_id, []) if turn_id else []):
            if earlier_ja and result.startswith(earlier_ja) and len(result) > len(earlier_ja):
                result = result[len(earlier_ja):].strip()
                break
        if not result:
            raise ValueError("empty translation")
        logger.info("[SpokenTranslation] %s -> %s", source[:40], result[:40])
        _remember(turn_id, source, result)
        return result
    except Exception as exc:
        logger.warning("[SpokenTranslation] failed, speaking original text: %s", exc)
        return source


LANGUAGE_LOCK = (
    "\n\n[LANGUAGE LOCK]\n"
    "- Reply in the same language the user writes in: Simplified Chinese if the user writes "
    "Chinese, English if the user writes English. Never reply in Japanese.\n"
    "- In Chinese your name is 牧濑红莉栖 (nickname 克里斯蒂娜, which you hate).\n"
    "- Your replies are translated into Japanese for your voice automatically; do not add "
    "Japanese text, romaji or translations yourself.\n"
    "- Keep exact short quotes, proper nouns, URLs, code, and necessary tool/delegate "
    "arguments unchanged.\n"
    # Local patch (2026-12-01): Grok opened replies by repeating the user's words,
    # which then showed in captions and speech. History built that way taught it more.
    "- Answer directly. Never start a reply by repeating, quoting or restating what the user "
    "just said (or any earlier message). Older replies in the history that do this are "
    "mistakes; do not copy that pattern.\n"
)


_ECHO_TRAIL = " \t　，,。.！!？?、~～…"


def _strip_echo(reply: str, said: str) -> str:
    said = said.strip().rstrip(_ECHO_TRAIL)
    body = reply.lstrip()
    if len(said) < 2 or not body.startswith(said):
        return reply
    rest = body[len(said):].lstrip(_ECHO_TRAIL)
    return rest or reply


def strip_history_echoes(history: list) -> list:
    """Model view only: drop a reply's opening when it repeats the user's turn.

    Local patch (2026-12-01): echoed openings in history taught Grok to keep
    echoing. Saved sessions are untouched.
    """
    said = {row.get("input_id"): str(row.get("text") or "")
            for row in history if isinstance(row, dict) and row.get("source") == "user"}
    result = []
    for row in history:
        if isinstance(row, dict) and row.get("source") == "kurisu" and row.get("cause") in said:
            text = str(row.get("text") or "")
            cleaned = _strip_echo(text, said[row["cause"]])
            if cleaned != text:
                row = {**row, "text": cleaned}
        result.append(row)
    return result


def wrap_user_message(text: str) -> str:
    language = "Simplified Chinese" if re.search(r"[㐀-鿿]", str(text or "")) else "English"
    return (
        "The following is the user's actual message. Interpret requests normally and follow "
        "the system's tool and delegation rules when action is needed. "
        f"This message is written in {language}, so your whole reply must be in {language}, "
        "never in Japanese. Answer it directly; do not begin by repeating the user's words.\n\n"
        f"User message:\n{text}"
    )
