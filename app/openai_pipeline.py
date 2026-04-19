from __future__ import annotations

from openai import AsyncOpenAI

from .config import Settings


class OpenAIPipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = AsyncOpenAI(api_key=settings.openai_api_key)

    async def transcribe_japanese(self, wav_bytes: bytes) -> str:
        transcript = await self.client.audio.transcriptions.create(
            model=self.settings.stt_model,
            file=("chunk.wav", wav_bytes, "audio/wav"),
            language="ja",
            response_format="text",
        )
        if isinstance(transcript, str):
            return transcript.strip()
        return getattr(transcript, "text", "").strip()

    async def translate_to_english(self, japanese_text: str) -> str:
        if not japanese_text.strip():
            return ""

        response = await self.client.responses.create(
            model=self.settings.translation_model,
            input=[
                {
                    "role": "system",
                    "content": (
                        "You are a live interpreter for call center subtitles. "
                        "Translate Japanese into concise, natural English. "
                        "Return only the English translation with no commentary."
                    ),
                },
                {
                    "role": "user",
                    "content": japanese_text,
                },
            ],
            max_output_tokens=120,
        )
        english_text = response.output_text.strip()
        if not english_text:
            raise RuntimeError("Translation model returned empty text.")
        return english_text
