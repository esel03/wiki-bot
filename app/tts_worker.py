"""The TTS worker: model selection and audio processing are internal to this module."""
import gc
import hashlib
import io
import logging
import os
import queue
import subprocess
import threading
import sys
import wave
from collections.abc import Iterator
from math import gcd
from pathlib import Path

import httpx

from app.contracts import OutputAudio, SpeechRequest
from app.tts_profile import ActiveVoice, load_voice

logger = logging.getLogger(__name__)
RATE = 24000
MAX_OUTPUT_BYTES = 14_400_000


def pcm_wave(data: bytes) -> OutputAudio:
    if not data or len(data) % 2:
        raise ValueError("Invalid generated PCM")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(RATE)
        stream.writeframes(data)
    return OutputAudio(buffer.getvalue())


def waveform_pcm(samples, rate: int) -> bytes:
    import numpy as np
    from scipy.signal import resample_poly

    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if rate != RATE:
        divisor = gcd(rate, RATE)
        samples = resample_poly(samples, RATE // divisor, rate // divisor)
    return np.clip(samples * 32768, -32768, 32767).astype("<i2").tobytes()


def wav_pcm(data: bytes) -> bytes:
    """Normalize external WAV providers to the fixed audio contract."""
    import soundfile as sf

    samples, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return waveform_pcm(samples.mean(axis=1), sr)


def tempo(chunks: Iterator[bytes], speed: float) -> Iterator[bytes]:
    """One continuous pitch-preserving filter, including for streaming output."""
    if speed == 1.0:
        yield from chunks
        return
    process = subprocess.Popen(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "s16le", "-ar", str(RATE), "-ac", "1",
         "-i", "pipe:0", "-af", f"atempo={speed}", "-f", "s16le", "pipe:1"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    failed = []

    def write():
        try:
            with process.stdin as stdin:
                for chunk in chunks:
                    stdin.write(chunk)
        except BaseException as error:
            failed.append(error)

    writer = threading.Thread(target=write, daemon=True)
    writer.start()
    try:
        remainder = b""
        while data := process.stdout.read(4096):
            data = remainder + data
            end = len(data) - len(data) % 2
            if end:
                yield data[:end]
            remainder = data[end:]
        writer.join()
        if failed:
            raise failed[0]
        if process.wait() or remainder:
            raise RuntimeError("Audio tempo filter failed")
    finally:
        if process.poll() is None:
            process.kill()
        writer.join()
        process.wait()
        process.stdout.close()


class QwenEngine:
    def __init__(self, active: ActiveVoice):
        import torch

        device = os.environ.get("SPEECH_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
        dtype = torch.float32 if device == "cpu" else (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )
        self.streaming = active.model.streaming
        if self.streaming:
            from faster_qwen3_tts import FasterQwen3TTS
            self.model = FasterQwen3TTS.from_pretrained(active.model.model, device=device, dtype=dtype)
            self.base = self.model.model
        else:
            from qwen_tts import Qwen3TTSModel
            self.model = Qwen3TTSModel.from_pretrained(active.model.model, device_map=device, dtype=dtype)
            self.base = self.model
        self.clone_key = None
        self.clone_prompt = None

    def _reference_prompt(self, active: ActiveVoice):
        import soundfile as sf

        path = active.reference_path
        profile = active.profile
        data = path.read_bytes()
        key = (hashlib.sha256(data).digest(), profile.reference_text, profile.x_vector_only)
        if key != self.clone_key:
            samples, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
            if not 1 <= len(samples) / rate <= 60:
                raise ValueError("Reference audio must last between 1 and 60 seconds")
            self.clone_prompt = self.base.create_voice_clone_prompt(
                ref_audio=(samples.mean(axis=1), rate), ref_text=profile.reference_text or None,
                x_vector_only_mode=profile.x_vector_only,
            )
            self.clone_key = key
        return self.clone_prompt

    def generate(self, active: ActiveVoice, request: SpeechRequest) -> Iterator[bytes]:
        profile = active.profile
        args = {"text": request.text, "language": profile.language, "max_new_tokens": 2048}
        mode = active.model.mode
        if mode == "custom":
            method = "generate_custom_voice"
            args["speaker"] = profile.voice
            if profile.instruct:
                args["instruct"] = profile.instruct
        elif mode == "design":
            method = "generate_voice_design"
            args["instruct"] = profile.instruct
        else:
            method = "generate_voice_clone"
            args["voice_clone_prompt"] = self._reference_prompt(active)
            if self.streaming:
                args["ref_text"] = profile.reference_text
                if profile.instruct:
                    args["instruct"] = profile.instruct
        if self.streaming:
            generate = getattr(self.model, method + "_streaming")
            for samples, rate, _ in generate(**args, chunk_size=8):
                if len(samples):
                    yield waveform_pcm(samples, rate)
        else:
            waveforms, rate = getattr(self.model, method)(**args)
            yield waveform_pcm(waveforms[0], rate)


class HttpEngine:
    """Any external OpenAI-compatible HTTP TTS that returns a complete WAV."""
    def generate(self, active: ActiveVoice, request: SpeechRequest) -> Iterator[bytes]:
        spec, profile = active.model, active.profile
        payload = {"model": spec.model, "input": request.text, "voice": profile.voice, "response_format": "wav"}
        if profile.instruct:
            payload["instructions"] = profile.instruct
        headers = {}
        if spec.api_key_env:
            headers["Authorization"] = "Bearer " + os.environ[spec.api_key_env]
        response = httpx.post(spec.endpoint, json=payload, headers=headers, timeout=240)
        response.raise_for_status()
        yield wav_pcm(response.content)


class TTSWorker:
    def __init__(self, config_dir: Path | None = None):
        self.config_dir = config_dir
        self.lock = threading.Lock()
        self.engine_key = None
        self.engine = None

    def _ensure_engine(self, active: ActiveVoice):
        key = active.model
        if key != self.engine_key:
            new_engine = HttpEngine() if key.engine == "http" else QwenEngine(active)
            previous = self.engine
            self.engine = new_engine
            self.engine_key = key
            del previous
            gc.collect()
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("TTS model loaded: %s (%s)", key.model, key.engine)
        return self.engine

    def warmup(self):
        with self.lock:
            self._ensure_engine(load_voice(self.config_dir))

    def stream(self, request: SpeechRequest) -> Iterator[bytes]:
        """Run inference on a dedicated thread, with bounded output buffering."""
        messages = queue.Queue(maxsize=12)
        stopped = threading.Event()
        end = object()

        def put(value):
            while not stopped.is_set():
                try:
                    messages.put(value, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def produce():
            try:
                with self.lock:
                    if stopped.is_set():
                        return
                    active = load_voice(self.config_dir)
                    engine = self._ensure_engine(active)
                    chunks = engine.generate(active, request)
                    filtered = tempo(chunks, active.profile.speed)
                    total = 0
                    try:
                        for chunk in filtered:
                            total += len(chunk)
                            if total > MAX_OUTPUT_BYTES:
                                raise ValueError("TTS output exceeds the audio contract")
                            if chunk and not put(chunk):
                                break
                        if total == 0:
                            raise ValueError("TTS returned empty audio")
                    finally:
                        filtered.close()
                        chunks.close()
            except Exception as error:
                put(error)
            finally:
                put(end)

        thread = threading.Thread(target=produce, daemon=True)
        thread.start()
        try:
            while True:
                result = messages.get()
                if result is end:
                    return
                if isinstance(result, Exception):
                    raise result
                yield result
        finally:
            stopped.set()
            thread.join(timeout=2)

    def synthesize(self, request: SpeechRequest) -> OutputAudio:
        return pcm_wave(b"".join(self.stream(request)))
