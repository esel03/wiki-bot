import asyncio
import io
import os
import struct
import unittest
import wave
from unittest.mock import patch

import grpc
import httpx
import numpy as np
from fastapi.testclient import TestClient
from yandex.cloud.ai.tts.v3 import tts_pb2 as tts

from app.bootstrap import build_services
from app.config import Settings
from app.contracts import (
    Component, DialogueReply, ErrorCode, ModuleError, OutputAudio, PCMOutputChunk, SpeechRequest,
    StreamingSpeechSynthesizer,
)
from app.main import create_app
from app.session import Services
from app.speechkit_tts import PCMConverter, SpeechKitSynthesizer
from app.tts import MLXSynthesizer
from app.turn_detector import AcousticTurnDetector
from test_server_vad import Dialogue as GateDialogue, FakeVAD, FIRST, SECOND, NEW, STT, event, settings, speak, wait_for


class RpcFailure(grpc.RpcError):
    def __init__(self, status):
        self.status = status

    def code(self):
        return self.status


class FakeCall:
    def __init__(self, messages, responses, *, block_at=None, block_text=None):
        self.messages = messages
        self.responses = responses
        self.block_at = block_at
        self.block_text = block_text
        self.requests = []
        self.index = 0
        self.cancelled = False
        self.finished = False
        self.waiting = asyncio.Event()
        self.resume = asyncio.Event()

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.requests:
            self.requests = [message async for message in self.messages]
            if self.block_text and self.requests[1].synthesis_input.text.strip() == self.block_text:
                self.block_at = 1
        if self.index == self.block_at:
            self.waiting.set()
            await self.resume.wait()
        if self.index >= len(self.responses):
            self.finished = True
            raise StopAsyncIteration
        value = self.responses[self.index]
        self.index += 1
        if isinstance(value, Exception):
            self.finished = True
            raise value
        return tts.StreamSynthesisResponse(audio_chunk=tts.AudioChunk(data=value))

    def done(self):
        return self.finished or self.cancelled

    def cancel(self):
        self.cancelled = True
        self.resume.set()


class FakeStub:
    def __init__(self, responses=None, **options):
        self.responses = responses if responses is not None else [bytes(4096), bytes(4096)]
        self.options = options
        self.calls = []
        self.metadata = None
        self.timeout = None

    def StreamSynthesis(self, messages, *, metadata, timeout):
        self.metadata, self.timeout = metadata, timeout
        call = FakeCall(messages, self.responses, **self.options)
        self.calls.append(call)
        return call


def cloud_settings(**overrides):
    return Settings(**{
        "tts_provider": "speechkit", "yc_speechkit_api_key": "fake-test-key",
        "speechkit_tts_remote_sample_rate": 24000, "speechkit_tts_max_concurrent": 1,
        **overrides,
    })


class AdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_contract_and_first_pcm_before_upstream_eof(self):
        stub = FakeStub(block_at=1)
        adapter = SpeechKitSynthesizer(cloud_settings(), stub)
        self.assertIsInstance(adapter, StreamingSpeechSynthesizer)
        request = SpeechRequest(text="Привет!" * 140)
        stream = adapter.stream(request)
        chunk = await anext(stream)
        self.assertIsInstance(chunk, PCMOutputChunk)
        call = stub.calls[0]
        self.assertFalse(call.done())
        options = call.requests[0].options
        self.assertEqual((options.voice, options.role, options.speed), ("masha", "friendly", 1.0))
        self.assertEqual(options.model, "")
        self.assertEqual(options.output_audio_spec.raw_audio.sample_rate_hertz, 24000)
        self.assertEqual(stub.metadata, (("authorization", "Api-Key fake-test-key"),))
        self.assertEqual(stub.timeout, 60)
        self.assertEqual(call.requests[1].synthesis_input.text, request.text + " ")
        self.assertTrue(call.requests[2].HasField("force_synthesis"))
        await stream.aclose()
        self.assertTrue(call.cancelled)
        self.assertEqual(adapter.slots._value, 1)

    async def test_resample_wav_split_samples_and_flush(self):
        source = b"".join(struct.pack("<h", i % 1000) for i in range(16000))
        stub = FakeStub([source[:3], b"", source[3:731], source[731:]])
        adapter = SpeechKitSynthesizer(cloud_settings(speechkit_tts_remote_sample_rate=16000), stub)
        audio = await adapter.synthesize(SpeechRequest(text="Проверка голоса."))
        self.assertIsInstance(audio, OutputAudio)
        with wave.open(io.BytesIO(audio.data), "rb") as wav:
            self.assertEqual((wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()), (24000, 1, 2, 24000))
            pcm = wav.readframes(wav.getnframes())
        converter = PCMConverter(16000)
        reference = converter.feed(source) + converter.finish()
        actual_samples = np.frombuffer(pcm, dtype="<i2").astype(np.int32)
        reference_samples = np.frombuffer(reference, dtype="<i2").astype(np.int32)
        # SoXR applies low-level dithering to int16 output.
        self.assertLessEqual(np.max(np.abs(actual_samples - reference_samples)), 2)

    async def test_odd_remainder_empty_audio_and_grpc_errors(self):
        cases = [([b"\x00"], ErrorCode.INVALID_RESPONSE), ([b""], ErrorCode.INVALID_RESPONSE)]
        for status, expected in (
            (grpc.StatusCode.DEADLINE_EXCEEDED, ErrorCode.TIMEOUT),
            (grpc.StatusCode.UNAUTHENTICATED, ErrorCode.ACCESS_DENIED),
            (grpc.StatusCode.PERMISSION_DENIED, ErrorCode.ACCESS_DENIED),
            (grpc.StatusCode.RESOURCE_EXHAUSTED, ErrorCode.UNAVAILABLE),
            (grpc.StatusCode.UNAVAILABLE, ErrorCode.UNAVAILABLE),
            (grpc.StatusCode.INVALID_ARGUMENT, ErrorCode.INVALID_RESPONSE),
        ):
            cases.append(([RpcFailure(status)], expected))
        for responses, expected in cases:
            with self.subTest(expected=expected):
                stub = FakeStub(responses)
                adapter = SpeechKitSynthesizer(cloud_settings(), stub)
                with self.assertRaises(ModuleError) as caught:
                    await adapter.synthesize(SpeechRequest(text="Проверка."))
                self.assertEqual((caught.exception.component, caught.exception.code), (Component.TTS, expected))
                self.assertEqual(len(stub.calls), 1)
                self.assertEqual(adapter.slots._value, 1)

    async def test_partial_failure_is_not_retried(self):
        stub = FakeStub([bytes(4096), RpcFailure(grpc.StatusCode.UNAVAILABLE)])
        adapter = SpeechKitSynthesizer(cloud_settings(), stub)
        stream = adapter.stream(SpeechRequest(text="Проверка."))
        self.assertIsInstance(await anext(stream), PCMOutputChunk)
        with self.assertRaises(ModuleError):
            await anext(stream)
        self.assertEqual(len(stub.calls), 1)

    async def test_cancel_before_first_pcm_and_mid_stream(self):
        for block_at in (0, 1):
            stub = FakeStub(block_at=block_at)
            adapter = SpeechKitSynthesizer(cloud_settings(), stub)
            stream = adapter.stream(SpeechRequest(text="Проверка."))
            if block_at:
                await anext(stream)
            waiting = asyncio.create_task(anext(stream))
            while not stub.calls:
                await asyncio.sleep(0)
            await asyncio.wait_for(stub.calls[0].waiting.wait(), 1)
            waiting.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await waiting
            self.assertTrue(stub.calls[0].cancelled)
            self.assertEqual(adapter.slots._value, 1)
            stub.options.clear()
            new_audio = await adapter.synthesize(SpeechRequest(text="Новый ответ."))
            self.assertIsInstance(new_audio, OutputAudio)
            self.assertEqual(len(stub.calls), 2)

    async def test_voice_and_key_validation_and_provider_switch(self):
        with patch.dict(os.environ, {"SPEECHKIT_TTS_REMOTE_SAMPLE_RATE": "16000"}):
            self.assertEqual(Settings().speechkit_tts_remote_sample_rate, 16000)
        with self.assertRaises(ValueError):
            SpeechKitSynthesizer(cloud_settings(yc_speechkit_api_key=None), FakeStub())
        with self.assertRaises(ValueError):
            SpeechKitSynthesizer(cloud_settings(speechkit_tts_voice="masha", speechkit_tts_role="neutral"), FakeStub())
        async with httpx.AsyncClient() as client:
            async with build_services(client, Settings(tts_provider="qwen", yc_speechkit_api_key=None)) as services:
                self.assertIsInstance(services.tts, MLXSynthesizer)
            async with build_services(client, cloud_settings()) as services:
                self.assertIsInstance(services.tts, SpeechKitSynthesizer)


class FixedDialogue:
    async def respond(self, request, progress):
        return DialogueReply(text="Привет.")


class WireTests(unittest.TestCase):
    def test_v1_wav_v2_raw_pcm(self):
        adapter = SpeechKitSynthesizer(cloud_settings(), FakeStub())
        app = create_app(Settings(stream_audio=True, stream_answer=False, server_vad=False), Services(STT(), adapter, FixedDialogue()))
        with TestClient(app) as client:
            for version in ("", "/v2"):
                with client.websocket_connect("/ws" + version) as socket:
                    socket.receive_json()
                    if version:
                        socket.send_json({"type": "question", "text": "Привет"})
                    else:
                        socket.send_text("Привет")
                    audio = bytearray()
                    while True:
                        message = socket.receive()
                        if message.get("bytes") is not None:
                            audio.extend(message["bytes"])
                        elif '"turn_done"' in message.get("text", ""):
                            break
                    if version:
                        self.assertEqual(bytes(audio), bytes(8192))
                    else:
                        self.assertIsInstance(OutputAudio(bytes(audio)), OutputAudio)

    def test_actual_speechkit_adapter_v3_interrupt(self):
        stt, llm = STT(), GateDialogue()
        stub = FakeStub(block_text=SECOND)
        adapter = SpeechKitSynthesizer(cloud_settings(), stub)
        config = settings()
        app = create_app(config, Services(stt, adapter, llm), lambda: AcousticTurnDetector(FakeVAD(), config))
        with TestClient(app) as client, client.websocket_connect("/ws/v3") as socket:
            event(socket)
            speak(socket)
            wait_for(socket, "segment_end", 1)
            socket.send_json({"type": "segment_played", "turn_id": 1, "index": 1})
            wait_for(socket, "segment_start", 1)
            wait_for(socket, "pcm", 1)
            speak(socket)
            self.assertEqual(wait_for(socket, "turn_cancelled", 1)["heard_text"], FIRST)
            self.assertEqual(wait_for(socket, "answer", 2)["text"], NEW)
            wait_for(socket, "segment_end", 2)
            socket.send_json({"type": "segment_played", "turn_id": 2, "index": 1})
            wait_for(socket, "turn_done", 2)
            socket.send_json({"type": "playback_done", "turn_id": 2})
            self.assertTrue(stub.calls[1].cancelled)
            self.assertTrue(llm.closed)
            self.assertEqual(llm.requests[1].interrupted.heard_text, FIRST)
            self.assertEqual(len(stub.calls), 3)

    def test_explicit_stop_and_disconnect_cancel_rpc(self):
        for explicit in (True, False):
            with self.subTest(explicit=explicit):
                stub = FakeStub(block_at=1)
                adapter = SpeechKitSynthesizer(cloud_settings(), stub)
                config = settings()
                app = create_app(config, Services(STT(), adapter, FixedDialogue()), lambda: AcousticTurnDetector(FakeVAD(), config))
                with TestClient(app) as client, client.websocket_connect("/ws/v3") as socket:
                    event(socket)
                    socket.send_json({"type": "question", "text": "Привет"})
                    wait_for(socket, "pcm", 1)
                    if explicit:
                        socket.send_json({"type": "stop", "turn_id": 1})
                        wait_for(socket, "turn_cancelled", 1)
                self.assertTrue(stub.calls[0].cancelled)
