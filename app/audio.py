from __future__ import annotations

import io
import wave


def pcm_duration_ms(pcm_bytes: bytes, sample_rate: int, channels: int = 1) -> int:
    bytes_per_sample = 2
    frame_count = len(pcm_bytes) / (bytes_per_sample * channels)
    return int((frame_count / sample_rate) * 1000)


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int, channels: int = 1) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_bytes)
    buffer.seek(0)
    return buffer.read()

