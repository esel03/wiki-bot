import json
import unittest

from fastapi.testclient import TestClient

from app.config import Settings
from app.contracts import (
    DialogueReply, PCMInputChunk, PCMOutputChunk, SpeechRequest, Transcript,
)
from app.main import create_app
from app.session import Services


class FakeStream:
    def __init__(self):
        self.chunks = []
        self.closed = False

    async def feed(self, chunk: PCMInputChunk) -> Transcript:
        self.chunks.append(chunk.data)
        return Transcript(text="Кто" if len(self.chunks) == 1 else "Кто полетел в космос?")

    async def finish(self) -> Transcript:
        return Transcript(text="Кто полетел в космос?")

    async def close(self):
        self.closed = True


class FakeSTT:
    def __init__(self):
        self.sessions = []

    async def transcribe(self, audio):
        return Transcript(text="Кто полетел в космос?")

    async def open_stream(self):
        result = FakeStream()
        self.sessions.append(result)
        return result


class FakeDialogue:
    async def respond(self, request, progress):
        await progress("planning")
        return DialogueReply(text="Юрий Гагарин.")


class FakeTTS:
    async def synthesize(self, request: SpeechRequest):
        raise AssertionError("V2 must use the streaming interface")

    async def stream(self, request: SpeechRequest):
        yield PCMOutputChunk(b"\x00\x00" * 100)
        yield PCMOutputChunk(b"\x01\x00" * 100)


class StreamContracts(unittest.TestCase):
    def test_partial_recognition_and_progressive_audio(self):
        stt = FakeSTT()
        app = create_app(Settings(stream_audio=True), Services(stt, FakeTTS(), FakeDialogue()))
        with TestClient(app) as client:
            self.assertEqual(client.get("/capabilities").json(), {"stream_audio": True})
            with client.websocket_connect("/ws/v2") as socket:
                self.assertEqual(socket.receive_json(), {"type": "ready"})
                socket.send_json({"type": "speech_start"})
                socket.send_bytes(b"\x00\x00" * 100)
                self.assertEqual(socket.receive_json(), {"type": "transcript_partial", "text": "Кто"})
                socket.send_bytes(b"\x00\x00" * 100)
                self.assertEqual(socket.receive_json()["text"], "Кто полетел в космос?")
                socket.send_json({"type": "speech_end"})
                events = []
                while True:
                    message = socket.receive()
                    if message.get("bytes") is not None:
                        events.append(message["bytes"])
                    else:
                        event = json.loads(message["text"])
                        events.append(event)
                        if event["type"] == "turn_done":
                            break
                self.assertIn({"type": "audio_start", "sample_rate": 24000, "format": "pcm_s16le", "channels": 1}, events)
                self.assertEqual([x for x in events if isinstance(x, bytes)], [b"\x00\x00" * 100, b"\x01\x00" * 100])
                self.assertIn({"type": "audio_end"}, events)
                self.assertTrue(stt.sessions[0].closed)
                self.assertIn({"type": "transcript", "text": "Кто полетел в космос?"}, events)

    def test_invalid_frame_recovers_at_end_of_turn(self):
        stt = FakeSTT()
        with TestClient(create_app(Settings(stream_audio=True), Services(stt, FakeTTS(), FakeDialogue()))) as client:
            with client.websocket_connect("/ws/v2") as socket:
                socket.receive_json()
                socket.send_json({"type": "speech_start"})
                socket.send_bytes(b"invalid")
                socket.send_json({"type": "speech_end"})
                self.assertEqual(socket.receive_json()["state"], "transcribing")
                self.assertEqual(socket.receive_json()["type"], "error")
                self.assertEqual(socket.receive_json()["state"], "ready")
                self.assertEqual(socket.receive_json()["type"], "turn_done")
                self.assertTrue(stt.sessions[0].closed)


if __name__ == "__main__":
    unittest.main()
