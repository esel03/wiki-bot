"""Shared conversion of the TTS contract's raw PCM to its WAV container."""
import io
import wave

from app.contracts import OutputAudio

OUTPUT_RATE = 24000
MAX_OUTPUT_PCM_BYTES = OUTPUT_RATE * 2 * 300


def pcm_wave(data: bytes) -> OutputAudio:
    if not data or len(data) % 2:
        raise ValueError("Invalid generated PCM")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(OUTPUT_RATE)
        stream.writeframes(data)
    return OutputAudio(buffer.getvalue())
