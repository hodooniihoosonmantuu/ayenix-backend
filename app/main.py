from __future__ import annotations

import asyncio
import base64
import contextlib
import json
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from .audio import pcm16_to_wav_bytes, pcm_duration_ms
from .config import get_settings
from .openai_pipeline import OpenAIPipeline
from .transcript_store import TranscriptStore

settings = get_settings()
pipeline = OpenAIPipeline(settings)
transcript_store = TranscriptStore()

app = FastAPI(title=settings.app_name)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TranslationSession:
    def __init__(self, websocket: WebSocket) -> None:
        self.websocket = websocket
        self.session_id = str(uuid4())
        self.sample_rate = settings.input_sample_rate
        self.buffer = bytearray()
        self.queue: asyncio.Queue[dict | None] = asyncio.Queue()
        self.send_lock = asyncio.Lock()
        self.worker_task: asyncio.Task | None = None
        self.segment_index = 0
        self.processed_ms = 0
        self.chunk_bytes = int(
            (self.sample_rate * 2) * (settings.processing_chunk_ms / 1000)
        )
        self.max_buffer_bytes = self.sample_rate * 2 * settings.max_buffer_seconds
        transcript_store.create_session(self.session_id)

    async def run(self) -> None:
        await self.websocket.accept()
        self.worker_task = asyncio.create_task(self._process_queue())
        await self._send_json(
            {
                "type": "session.started",
                "sessionId": self.session_id,
                "sampleRate": self.sample_rate,
                "chunkMs": settings.processing_chunk_ms,
                "downloadJsonUrl": f"/api/transcripts/{self.session_id}.json",
                "downloadTextUrl": f"/api/transcripts/{self.session_id}.txt",
            }
        )

        try:
            while True:
                raw_message = await self.websocket.receive_text()
                message = json.loads(raw_message)
                await self._handle_message(message)
        except WebSocketDisconnect:
            pass
        finally:
            await self._shutdown()

    async def _handle_message(self, message: dict) -> None:
        message_type = message.get("type")

        if message_type == "start":
            requested_rate = int(message.get("sampleRate") or settings.input_sample_rate)
            if requested_rate > 0:
                self.sample_rate = requested_rate
                self.chunk_bytes = int(
                    (self.sample_rate * 2) * (settings.processing_chunk_ms / 1000)
                )
                self.max_buffer_bytes = self.sample_rate * 2 * settings.max_buffer_seconds
            await self._send_json(
                {
                    "type": "session.ready",
                    "sessionId": self.session_id,
                    "sampleRate": self.sample_rate,
                }
            )
            return

        if message_type == "audio":
            audio_payload = message.get("audio")
            if not audio_payload:
                return
            pcm_chunk = base64.b64decode(audio_payload)
            self.buffer.extend(pcm_chunk)
            if len(self.buffer) > self.max_buffer_bytes:
                overflow = len(self.buffer) - self.max_buffer_bytes
                del self.buffer[:overflow]
                await self._send_json(
                    {
                        "type": "session.warning",
                        "message": "Audio buffer overflowed. Oldest audio was dropped.",
                    }
                )
            await self._drain_buffer(force=False)
            return

        if message_type == "stop":
            await self._drain_buffer(force=True)
            await self.queue.put(None)
            await self.queue.join()
            await self._send_json(
                {
                    "type": "session.completed",
                    "sessionId": self.session_id,
                    "downloadJsonUrl": f"/api/transcripts/{self.session_id}.json",
                    "downloadTextUrl": f"/api/transcripts/{self.session_id}.txt",
                }
            )
            return

    async def _drain_buffer(self, force: bool) -> None:
        while len(self.buffer) >= self.chunk_bytes:
            pcm_bytes = bytes(self.buffer[: self.chunk_bytes])
            del self.buffer[: self.chunk_bytes]
            await self._enqueue_segment(pcm_bytes)

        if force and self.buffer:
            pcm_bytes = bytes(self.buffer)
            self.buffer.clear()
            await self._enqueue_segment(pcm_bytes)

    async def _enqueue_segment(self, pcm_bytes: bytes) -> None:
        duration_ms = pcm_duration_ms(pcm_bytes, self.sample_rate)
        segment = {
            "id": self.segment_index,
            "pcm": pcm_bytes,
            "start_ms": self.processed_ms,
            "end_ms": self.processed_ms + duration_ms,
        }
        self.segment_index += 1
        self.processed_ms += duration_ms
        await self.queue.put(segment)

    async def _process_queue(self) -> None:
        while True:
            segment = await self.queue.get()
            try:
                if segment is None:
                    return

                wav_bytes = pcm16_to_wav_bytes(segment["pcm"], self.sample_rate)
                japanese_text = await pipeline.transcribe_japanese(wav_bytes)
                await self._send_json(
                    {
                        "type": "segment.partial",
                        "sessionId": self.session_id,
                        "segmentId": segment["id"],
                        "startMs": segment["start_ms"],
                        "endMs": segment["end_ms"],
                        "japanese": japanese_text,
                    }
                )

                english_text = await pipeline.translate_to_english(japanese_text)
                entry = {
                    "segment_id": segment["id"],
                    "start_ms": segment["start_ms"],
                    "end_ms": segment["end_ms"],
                    "japanese": japanese_text,
                    "english": english_text,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
                transcript_store.add_entry(self.session_id, entry)

                await self._send_json(
                    {
                        "type": "segment.final",
                        "sessionId": self.session_id,
                        "segmentId": segment["id"],
                        "startMs": segment["start_ms"],
                        "endMs": segment["end_ms"],
                        "japanese": japanese_text,
                        "english": english_text,
                        "entry": entry,
                    }
                )
            except Exception as exc:  # pragma: no cover - runtime safeguard
                await self._send_json(
                    {
                        "type": "segment.error",
                        "sessionId": self.session_id,
                        "message": str(exc),
                    }
                )
            finally:
                self.queue.task_done()

    async def _send_json(self, payload: dict) -> None:
        async with self.send_lock:
            await self.websocket.send_json(payload)

    async def _shutdown(self) -> None:
        self.buffer.clear()
        with contextlib.suppress(Exception):
            await self.queue.put(None)
        if self.worker_task is not None:
            with contextlib.suppress(Exception):
                await self.worker_task


@app.get("/api/health")
async def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/transcripts/{session_id}.json")
async def download_transcript_json(session_id: str) -> dict:
    session = transcript_store.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Transcript session not found.")
    return session


@app.get("/api/transcripts/{session_id}.txt")
async def download_transcript_text(session_id: str) -> PlainTextResponse:
    content = transcript_store.as_text(session_id)
    if content is None:
        raise HTTPException(status_code=404, detail="Transcript session not found.")
    return PlainTextResponse(
        content=content,
        media_type="text/plain",
        headers={
            "Content-Disposition": f'attachment; filename="transcript-{session_id}.txt"'
        },
    )


@app.websocket("/ws/translate")
async def translate_socket(websocket: WebSocket) -> None:
    session = TranslationSession(websocket)
    await session.run()

