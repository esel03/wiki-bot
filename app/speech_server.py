"""Linux Qwen speech workers, exposing the same HTTP interface as MLX Audio.

Run stt_app and tts_app in separate Python environments because the official
Qwen packages pin different transformers versions.
"""
import io
import os
import wave
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

from app.config import Settings
from app.contracts import InputAudio, MAX_INPUT_BYTES, OutputAudio, SpeechRequest


def device_options():
    import torch

    device = os.environ.get("SPEECH_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    if device.startswith("cuda"):
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return {"device_map": device, "dtype": dtype}


def load_stt(settings: Settings):
    from qwen_asr import Qwen3ASRModel

    return Qwen3ASRModel.from_pretrained(
        settings.stt_model, **device_options(),
        max_inference_batch_size=1, max_new_tokens=512,
    )


def load_tts(settings: Settings):
    from qwen_tts import Qwen3TTSModel

    return Qwen3TTSModel.from_pretrained(settings.tts_model, **device_options())


@asynccontextmanager
async def stt_lifespan(app: FastAPI):
    app.state.settings = Settings()
    app.state.model = load_stt(app.state.settings)
    app.state.lock = Lock()
    yield


@asynccontextmanager
async def tts_lifespan(app: FastAPI):
    app.state.settings = Settings()
    app.state.model = load_tts(app.state.settings)
    app.state.lock = Lock()
    yield


stt_app = FastAPI(title="Qwen STT", lifespan=stt_lifespan)
tts_app = FastAPI(title="Qwen TTS", lifespan=tts_lifespan)


@stt_app.get("/health")
@tts_app.get("/health")
def health():
    return {"status": "ok"}


@stt_app.post("/v1/audio/transcriptions")
def transcribe(file: UploadFile = File(...)):
    import numpy as np

    try:
        audio = InputAudio(file.file.read(MAX_INPUT_BYTES + 1))
    except ValueError as error:
        raise HTTPException(400, "Invalid input WAV") from error
    with wave.open(io.BytesIO(audio.data), "rb") as stream:
        samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float32) / 32768
    with stt_app.state.lock:
        result = stt_app.state.model.transcribe(audio=(samples, 16000), language="Russian")
    return {"text": result[0].text.strip()}


class SynthesisBody(BaseModel):
    input: str
    voice: str | None = None


@tts_app.post("/v1/audio/speech")
def synthesize(body: SynthesisBody):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from math import gcd

    request = SpeechRequest(text=body.input)
    with tts_app.state.lock:
        waveforms, sample_rate = tts_app.state.model.generate_custom_voice(
            text=request.text, language="Russian",
            speaker=body.voice or tts_app.state.settings.tts_voice,
            max_new_tokens=2048,
        )
    samples = np.asarray(waveforms[0], dtype=np.float32).reshape(-1)
    if sample_rate != 24000:
        divisor = gcd(sample_rate, 24000)
        samples = resample_poly(samples, 24000 // divisor, sample_rate // divisor)
    output = io.BytesIO()
    sf.write(output, samples, 24000, format="WAV", subtype="PCM_16")
    audio = OutputAudio(output.getvalue())
    return Response(content=audio.data, media_type="audio/wav")
