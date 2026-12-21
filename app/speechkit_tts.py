"""Yandex SpeechKit General, adapted to the provider-independent TTS contracts."""
import asyncio
import tomllib
from collections.abc import AsyncIterator, Iterator

import grpc
import numpy as np
import soxr
from yandex.cloud.ai.tts.v3 import tts_pb2 as tts

from app.config import Settings
from app.contracts import Component, ErrorCode, ModuleError, OutputAudio, PCMOutputChunk, SpeechRequest
from app.pcm import MAX_OUTPUT_PCM_BYTES, OUTPUT_RATE, pcm_wave

SPEECHKIT_ADDRESS = "tts.api.cloud.yandex.net:443"
OUTPUT_CHUNK_BYTES = 4096


class PCMConverter:
    """One stateful converter per RPC, preserving arbitrary upstream byte boundaries."""

    def __init__(self, source_rate: int):
        self.resampler = None if source_rate == OUTPUT_RATE else soxr.ResampleStream(
            source_rate, OUTPUT_RATE, 1, dtype="int16",
        )
        self.remainder = b""
        self.source_bytes = 0
        self.source_limit = source_rate * 2 * 300

    def feed(self, data: bytes) -> bytes:
        if not isinstance(data, bytes):
            raise ValueError("Invalid upstream PCM type")
        self.source_bytes += len(data)
        if self.source_bytes > self.source_limit:
            raise ValueError("SpeechKit output exceeds the audio duration contract")
        data = self.remainder + data
        end = len(data) - len(data) % 2
        self.remainder = data[end:]
        if not end:
            return b""
        pcm = data[:end]
        if self.resampler is None:
            return pcm
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.int16, copy=False)
        return self.resampler.resample_chunk(samples).astype("<i2", copy=False).tobytes()

    def finish(self) -> bytes:
        if self.remainder:
            raise ValueError("Incomplete upstream PCM sample")
        if self.resampler is None or not self.source_bytes:
            return b""
        return self.resampler.resample_chunk(np.empty(0, dtype=np.int16), last=True).astype("<i2", copy=False).tobytes()


def pcm_chunks(data: bytes) -> Iterator[PCMOutputChunk]:
    for offset in range(0, len(data), OUTPUT_CHUNK_BYTES):
        yield PCMOutputChunk(data[offset:offset + OUTPUT_CHUNK_BYTES])


def grpc_error_code(code: grpc.StatusCode) -> ErrorCode:
    if code == grpc.StatusCode.DEADLINE_EXCEEDED:
        return ErrorCode.TIMEOUT
    if code in (grpc.StatusCode.UNAUTHENTICATED, grpc.StatusCode.PERMISSION_DENIED):
        return ErrorCode.ACCESS_DENIED
    if code in (grpc.StatusCode.INVALID_ARGUMENT, grpc.StatusCode.FAILED_PRECONDITION, grpc.StatusCode.DATA_LOSS):
        return ErrorCode.INVALID_RESPONSE
    return ErrorCode.UNAVAILABLE


class SpeechKitSynthesizer:
    def __init__(self, settings: Settings, stub):
        if settings.yc_speechkit_api_key is None or not settings.yc_speechkit_api_key.get_secret_value().strip():
            raise ValueError("SpeechKit requires YC_SPEECHKIT_API_KEY in the web environment")
        with settings.speechkit_voices_path.open("rb") as file:
            voices = tomllib.load(file)["voices"]
        voice = settings.speechkit_tts_voice
        role = settings.speechkit_tts_role
        if voice not in voices or (role and role not in voices[voice]):
            raise ValueError("Unsupported SpeechKit General voice/role; see config/speechkit-voices.toml")
        self.settings = settings
        self.stub = stub
        self.api_key = settings.yc_speechkit_api_key
        self.slots = asyncio.Semaphore(settings.speechkit_tts_max_concurrent)

    async def _messages(self, request: SpeechRequest) -> AsyncIterator[tts.StreamSynthesisRequest]:
        cfg = self.settings
        yield tts.StreamSynthesisRequest(options=tts.SynthesisOptions(
            # General is the default model in StreamSynthesis; leave model unset.
            voice=cfg.speechkit_tts_voice,
            role=cfg.speechkit_tts_role,
            speed=cfg.speechkit_tts_speed,
            pitch_shift=cfg.speechkit_tts_pitch_shift,
            output_audio_spec=tts.AudioFormatOptions(raw_audio=tts.RawAudio(
                audio_encoding=tts.RawAudio.LINEAR16_PCM,
                sample_rate_hertz=cfg.speechkit_tts_remote_sample_rate,
            )),
        ))
        yield tts.StreamSynthesisRequest(synthesis_input=tts.SynthesisInput(text=request.text.rstrip() + " "))
        yield tts.StreamSynthesisRequest(force_synthesis=tts.ForceSynthesisEvent())

    async def stream(self, request: SpeechRequest) -> AsyncIterator[PCMOutputChunk]:
        try:
            await asyncio.wait_for(self.slots.acquire(), timeout=self.settings.speechkit_tts_timeout)
        except TimeoutError:
            raise ModuleError(Component.TTS, ErrorCode.TIMEOUT) from None
        call = None
        total = 0
        try:
            converter = PCMConverter(self.settings.speechkit_tts_remote_sample_rate)
            call = self.stub.StreamSynthesis(
                self._messages(request),
                metadata=(("authorization", f"Api-Key {self.api_key.get_secret_value()}"),),
                timeout=self.settings.speechkit_tts_timeout,
            )
            async for response in call:
                for chunk in pcm_chunks(converter.feed(response.audio_chunk.data)):
                    total += len(chunk.data)
                    if total > MAX_OUTPUT_PCM_BYTES:
                        raise ValueError("SpeechKit output exceeds the audio contract")
                    yield chunk
            for chunk in pcm_chunks(converter.finish()):
                total += len(chunk.data)
                if total > MAX_OUTPUT_PCM_BYTES:
                    raise ValueError("SpeechKit output exceeds the audio contract")
                yield chunk
            if not total:
                raise ValueError("SpeechKit returned no audio")
        except grpc.RpcError as error:
            # Only expose stable status codes; gRPC details can contain private text.
            raise ModuleError(Component.TTS, grpc_error_code(error.code())) from None
        except ModuleError:
            raise
        except (ValueError, TypeError, AttributeError, RuntimeError):
            raise ModuleError(Component.TTS, ErrorCode.INVALID_RESPONSE) from None
        finally:
            try:
                if call is not None and not call.done():
                    call.cancel()
            finally:
                self.slots.release()

    async def synthesize(self, request: SpeechRequest) -> OutputAudio:
        data = bytearray()
        async for chunk in self.stream(request):
            data.extend(chunk.data)
        return pcm_wave(bytes(data))
