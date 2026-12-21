import asyncio
import json
import struct
import unittest

from fastapi.testclient import TestClient

from app.config import Settings
from app.contracts import (
    DialogueReply, PCMInputChunk, PCMOutputChunk, Transcript, UtteranceAudio,
    UtteranceEnded, UtteranceLimit, UtteranceStarted,
)
from app.main import create_app
from app.session import Services
from app.turn_detector import AcousticTurnDetector

VOICE = b"\x01\x00" * 512
SILENCE = b"\x00\x00" * 512
FIRST = "Первая фраза."
SECOND = "Вторая фраза."
NEW = "Новый ответ."


class FakeVAD:
    def probability(self, frame):
        return 0.95 if frame.data == VOICE else 0.0


def settings(**overrides):
    return Settings(**{
        "stream_audio": True, "stream_answer": True, "server_vad": True,
        "vad_min_speech_ms": 64, "vad_end_silence_ms": 96, "vad_pre_roll_ms": 64,
        **overrides,
    })


class DetectorTests(unittest.TestCase):
    def test_short_noise_preroll_pause_and_end_with_split_frames(self):
        detector = AcousticTurnDetector(FakeVAD(), settings())
        self.assertEqual(detector.feed(PCMInputChunk(VOICE)), ())
        self.assertEqual(detector.feed(PCMInputChunk(SILENCE)), ())
        self.assertEqual(detector.feed(PCMInputChunk(SILENCE)), ())
        self.assertEqual(detector.feed(PCMInputChunk(VOICE[:100])), ())
        self.assertEqual(detector.feed(PCMInputChunk(VOICE[100:])), ())
        start, = detector.feed(PCMInputChunk(VOICE))
        self.assertIsInstance(start, UtteranceStarted)
        self.assertEqual(start.audio.data, SILENCE * 2 + VOICE * 2)
        self.assertEqual(detector.feed(PCMInputChunk(SILENCE)), ())
        pause, speech = detector.feed(PCMInputChunk(VOICE))
        self.assertEqual(pause, UtteranceAudio(PCMInputChunk(SILENCE)))
        self.assertEqual(speech, UtteranceAudio(PCMInputChunk(VOICE)))
        self.assertEqual(detector.feed(PCMInputChunk(SILENCE * 2)), ())
        *tail, end = detector.feed(PCMInputChunk(SILENCE))
        self.assertIsInstance(end, UtteranceEnded)
        self.assertEqual(len(tail), 3)

    def test_independent_detectors_and_barge_threshold(self):
        class MediumVAD:
            def probability(self, frame):
                return 0.65
        idle = AcousticTurnDetector(MediumVAD(), settings())
        active = AcousticTurnDetector(MediumVAD(), settings())
        self.assertTrue(idle.feed(PCMInputChunk(VOICE * 2)))
        self.assertEqual(active.feed(PCMInputChunk(VOICE * 2), assistant_active=True), ())

    def test_limit_suppresses_continuous_speech_until_silence(self):
        detector = AcousticTurnDetector(FakeVAD(), settings())
        self.assertIsInstance(detector.feed(PCMInputChunk(VOICE * 2))[0], UtteranceStarted)
        for _ in range(1873):
            detector.feed(PCMInputChunk(VOICE))
        self.assertEqual(detector.feed(PCMInputChunk(VOICE)), (UtteranceLimit(),))
        self.assertEqual(detector.feed(PCMInputChunk(VOICE * 2)), ())
        detector.feed(PCMInputChunk(SILENCE * 3))
        self.assertIsInstance(detector.feed(PCMInputChunk(VOICE * 2))[0], UtteranceStarted)


class Recognition:
    def __init__(self, number):
        self.number = number
        self.audio = []
        self.closed = False

    async def feed(self, chunk):
        self.audio.append(chunk.data)
        return Transcript(text=f"Вопрос {self.number}")

    async def finish(self):
        return Transcript(text=f"Вопрос {self.number}")

    async def close(self):
        self.closed = True


class STT:
    def __init__(self):
        self.streams = []

    async def transcribe(self, audio):
        raise AssertionError("Expected streaming STT")

    async def open_stream(self):
        result = Recognition(len(self.streams) + 1)
        self.streams.append(result)
        return result


class Dialogue:
    def __init__(self, block_planning=False):
        self.requests = []
        self.closed = False
        self.block_planning = block_planning

    async def respond(self, request, progress):
        raise AssertionError("Expected streaming dialogue")

    async def stream_reply(self, request, progress):
        self.requests.append(request)
        await progress("planning")
        if len(self.requests) == 1:
            try:
                if self.block_planning:
                    await asyncio.Event().wait()
                yield DialogueReply(text=FIRST)
                yield DialogueReply(text=SECOND)
                await asyncio.Event().wait()
            finally:
                self.closed = True
        else:
            yield DialogueReply(text=NEW)


class TTS:
    def __init__(self):
        self.requests = []
        self.closed = False

    async def synthesize(self, request):
        raise AssertionError("Expected streaming TTS")

    async def stream(self, request):
        self.requests.append(request.text)
        yield PCMOutputChunk(b"\x00\x00")
        if request.text == SECOND:
            try:
                await asyncio.Event().wait()
            finally:
                self.closed = True


def event(socket):
    message = socket.receive()
    if message.get("bytes") is not None:
        raw = message["bytes"]
        return {"type": "pcm", "turn_id": struct.unpack("!I", raw[:4])[0], "audio": raw[4:]}
    return json.loads(message["text"])


def wait_for(socket, kind, turn_id=None):
    while True:
        value = event(socket)
        if value["type"] == "error":
            raise AssertionError(value)
        if value["type"] == kind and (turn_id is None or value["turn_id"] == turn_id):
            return value


def speak(socket):
    socket.send_bytes(VOICE * 2)
    socket.send_bytes(VOICE * 3)
    socket.send_bytes(SILENCE * 3)


class ServerVADContracts(unittest.TestCase):
    def test_interrupt_stops_llm_and_tts_preserving_only_played_segments(self):
        stt, llm, tts = STT(), Dialogue(), TTS()
        config = settings()
        app = create_app(config, Services(stt, tts, llm), lambda: AcousticTurnDetector(FakeVAD(), config))
        with TestClient(app) as client:
            self.assertEqual(client.get("/capabilities").json(), {"stream_audio": True, "server_vad": True})
            with client.websocket_connect("/ws/v3") as socket:
                self.assertEqual(event(socket), {"type": "ready", "turn_id": 0})
                speak(socket)
                wait_for(socket, "turn_started", 1)
                wait_for(socket, "speech_ended", 1)
                wait_for(socket, "segment_end", 1)
                socket.send_json({"type": "segment_played", "turn_id": 1, "index": 1})
                wait_for(socket, "segment_start", 1)
                self.assertEqual(wait_for(socket, "pcm", 1)["audio"], b"\x00\x00")
                speak(socket)
                cancelled = wait_for(socket, "turn_cancelled", 1)
                self.assertEqual(cancelled["heard_text"], FIRST)
                wait_for(socket, "turn_started", 2)
                socket.send_json({"type": "segment_played", "turn_id": 1, "index": 2})
                response = wait_for(socket, "answer", 2)
                self.assertEqual(response["text"], NEW)
                wait_for(socket, "segment_end", 2)
                socket.send_json({"type": "segment_played", "turn_id": 2, "index": 1})
                wait_for(socket, "turn_done", 2)
                socket.send_json({"type": "playback_done", "turn_id": 2})
                socket.send_json({"type": "question", "text": "Продолжи"})
                wait_for(socket, "turn_started", 3)
                wait_for(socket, "answer", 3)
                self.assertTrue(llm.closed and tts.closed)
                self.assertTrue(all(stream.closed for stream in stt.streams))
                self.assertEqual(llm.requests[1].interrupted.question, "Вопрос 1")
                self.assertEqual(llm.requests[1].interrupted.heard_text, FIRST)
                self.assertEqual(llm.requests[1].history, ())
                self.assertEqual([turn.answer for turn in llm.requests[2].history], [FIRST, NEW])
                self.assertIsNone(llm.requests[2].interrupted)

    def test_interruption_during_planning_without_spoken_answer(self):
        stt, llm, tts = STT(), Dialogue(block_planning=True), TTS()
        config = settings()
        app = create_app(config, Services(stt, tts, llm), lambda: AcousticTurnDetector(FakeVAD(), config))
        with TestClient(app) as client, client.websocket_connect("/ws/v3") as socket:
            event(socket)
            socket.send_json({"type": "question", "text": "Первый вопрос"})
            wait_for(socket, "status", 1)
            speak(socket)
            self.assertEqual(wait_for(socket, "turn_cancelled", 1)["heard_text"], "")
            wait_for(socket, "answer", 2)
            self.assertTrue(llm.closed)
            self.assertEqual(llm.requests[1].interrupted.question, "Первый вопрос")
            self.assertEqual(llm.requests[1].interrupted.heard_text, "")
