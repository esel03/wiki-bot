"""Independent Linux Qwen STT and configured TTS workers."""
import asyncio
import io
import os
import wave
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

from app.config import Settings
from app.contracts import InputAudio, MAX_INPUT_BYTES, PCMInputChunk, SpeechRequest
from app.tts_worker import TTSWorker


def device_options():
    import torch

    device = os.environ.get("SPEECH_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if device == "cpu" else (
        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    )
    return {"device_map": device, "dtype": dtype}


def load_stt(settings: Settings):
    from qwen_asr import Qwen3ASRModel

    if os.environ.get("STT_ENGINE") == "vllm":
        return Qwen3ASRModel.LLM(
            model=settings.stt_model, gpu_memory_utilization=float(os.environ.get("STT_GPU_MEMORY", "0.15")),
            max_model_len=8192, max_num_seqs=1, enforce_eager=True,
            max_inference_batch_size=1, max_new_tokens=512,
        )
    return Qwen3ASRModel.from_pretrained(
        settings.stt_model, **device_options(),
        max_inference_batch_size=1, max_new_tokens=512,
    )


@asynccontextmanager
async def stt_lifespan(app: FastAPI):
    app.state.settings = Settings()
    app.state.model = load_stt(app.state.settings)
    app.state.lock = Lock()
    yield


@asynccontextmanager
async def tts_lifespan(app: FastAPI):
    app.state.worker = TTSWorker()
    app.state.worker.warmup()
    yield


stt_app = FastAPI(title="Qwen STT", lifespan=stt_lifespan)
tts_app = FastAPI(title="Configured TTS", lifespan=tts_lifespan)


@stt_app.get("/health")
@tts_app.get("/health")
def health():
    return {"status": "ok"}


def pcm_samples(data: bytes):
    import numpy as np
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768


def recognize(data: bytes) -> str:
    with stt_app.state.lock:
        result = stt_app.state.model.transcribe(audio=(pcm_samples(data), 16000), language="Russian")
    return result[0].text.strip()


@stt_app.post("/v1/audio/transcriptions")
def transcribe(file: UploadFile = File(...)):
    try:
        audio = InputAudio(file.file.read(MAX_INPUT_BYTES + 1))
    except ValueError as error:
        raise HTTPException(400, "Invalid input WAV") from error
    with wave.open(io.BytesIO(audio.data), "rb") as stream:
        return {"text": recognize(stream.readframes(stream.getnframes()))}


class ASRTurn:
    def __init__(self):
        self.model = stt_app.state.model
        self.vllm = self.model.backend == "vllm"
        self.total = 0
        self.last = ""
        self.buffer = bytearray()
        self.pending = 0
        self.state = self.model.init_streaming_state(language="Russian", chunk_size_sec=1.0) if self.vllm else None

    def feed(self, chunk: PCMInputChunk) -> str:
        self.total += len(chunk.data)
        if self.total > 16000 * 2 * 60:
            raise ValueError("Speech exceeds one minute")
        if self.vllm:
            with stt_app.state.lock:
                self.model.streaming_transcribe(pcm_samples(chunk.data), self.state)
            return self.state.text
        # CPU/Transformers alternative: refresh the cumulative partial every second.
        self.buffer.extend(chunk.data)
        self.pending += len(chunk.data)
        if self.pending >= 32000:
            self.last = recognize(bytes(self.buffer))
            self.pending = 0
        return self.last

    def finish(self) -> str:
        if not self.total:
            return ""
        if self.vllm:
            with stt_app.state.lock:
                self.model.finish_streaming_transcribe(self.state)
            return self.state.text
        return recognize(bytes(self.buffer))


@stt_app.websocket("/v1/audio/transcriptions/stream")
async def stt_stream(socket: WebSocket):
    await socket.accept()
    turn = ASRTurn()
    try:
        while True:
            message = await socket.receive()
            if message["type"] == "websocket.disconnect":
                return
            data = message.get("bytes")
            if data is not None:
                text = await asyncio.to_thread(turn.feed, PCMInputChunk(data))
                await socket.send_json({"text": text})
            elif message.get("text") == "finish":
                text = await asyncio.to_thread(turn.finish)
                await socket.send_json({"text": text})
                return
            else:
                await socket.close(code=1003)
                return
    except WebSocketDisconnect:
        return
    except Exception:
        await socket.close(code=1011)


class SynthesisBody(BaseModel):
    input: str
    # Legacy clients may include model/voice. The developer profile is authoritative.


@tts_app.post("/v1/audio/speech")
def synthesize(body: SynthesisBody):
    request = SpeechRequest(text=body.input)
    audio = tts_app.state.worker.synthesize(request)
    return Response(content=audio.data, media_type="audio/wav")


@tts_app.post("/v1/audio/speech/stream")
def synthesize_stream(body: SynthesisBody):
    request = SpeechRequest(text=body.input)
    return StreamingResponse(
        tts_app.state.worker.stream(request), media_type="application/octet-stream",
        headers={"X-Audio-Format": "pcm_s16le", "X-Audio-Sample-Rate": "24000", "X-Audio-Channels": "1"},
    )
