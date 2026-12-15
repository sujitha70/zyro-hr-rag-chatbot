"""Voice in and voice out.

Voice questions must go through exactly the same safety checks as typed ones,
so this module only does two narrow jobs and then hands the text back to the
normal pipeline in rag_core:

    microphone -> transcribe_audio()  -> transcript
    transcript -> rag_core.answer_question()  (input screen, PII mask, retrieval)

    answer -> clean_for_speech() -> speech_html() -> spoken in the browser

Transcription uses Groq Whisper, which is on the same GROQ_API_KEY the app
already uses, so there is no new service and no new key. The spoken answer
uses the browser's own speech engine (the Web Speech API), which is free, has
no key, and starts instantly, so nothing needs to be cached or hosted.
"""

from __future__ import annotations

import json
import os
import re

# Spoken answers are cut short on purpose: a short answer is easier to hear,
# and it keeps the demo snappy.
MAX_SPEECH_CHARS = 600
WHISPER_MODEL = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")


class TranscriptionError(Exception):
    """Raised when a recording cannot be turned into text."""


def clean_for_speech(text: str, limit: int = MAX_SPEECH_CHARS) -> str:
    """Turn an answer into something worth reading out loud.

    Removes markdown and any HTML, drops the angle brackets and slashes so the
    text can never break out of the script tag that speaks it, and shortens
    long answers.
    """
    if not text:
        return ""
    spoken = re.sub(r"<[^>]*>", " ", text)          # drop any html tags
    spoken = spoken.replace("<", " ").replace(">", " ")
    spoken = re.sub(r"[*_#`|\[\]]", " ", spoken)    # markdown noise
    spoken = re.sub(r"\s+", " ", spoken).strip()
    if len(spoken) > limit:
        spoken = spoken[:limit].rsplit(" ", 1)[0].rstrip(",;:") + "..."
    return spoken


def speech_html(text: str, rate: float = 1.0, lang: str = "en-IN") -> str:
    """A tiny page that speaks the text with the browser's speech engine.

    json.dumps gives a safe JavaScript string literal. The text is cleaned
    first, so even a hostile answer cannot inject script.
    """
    literal = json.dumps(clean_for_speech(text))
    return f"""<!DOCTYPE html>
<html><body>
<script>
  const text = {literal};
  function speak() {{
    if (!text || !window.speechSynthesis) return;
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = {rate};
    utterance.lang = "{lang}";
    window.speechSynthesis.speak(utterance);
  }}
  window.addEventListener("load", speak);
</script>
</body></html>"""


def transcribe_audio(data: bytes, filename: str = "question.wav") -> str:
    """Turn a recording into text with Groq Whisper.

    The language is left to auto-detection, so a question asked in Telugu,
    Hindi or English all work. Raises TranscriptionError with a message that
    is safe to show in the app.
    """
    if not data:
        raise TranscriptionError("the recording was empty")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise TranscriptionError("GROQ_API_KEY is not set, so audio cannot be transcribed")

    try:
        from groq import Groq  # installed with langchain-groq; also in requirements.txt
    except ImportError as exc:
        raise TranscriptionError("the groq package is missing (pip install groq)") from exc

    client = Groq(api_key=api_key)
    try:
        result = client.audio.transcriptions.create(
            file=(filename, data),
            model=WHISPER_MODEL,
            response_format="json",
        )
    except Exception as exc:  # network, quota, bad audio, ...
        raise TranscriptionError(f"could not transcribe the recording: {exc}") from exc

    text = (getattr(result, "text", "") or "").strip()
    if not text:
        raise TranscriptionError("I could not hear a question in that recording, please try again")
    return text
