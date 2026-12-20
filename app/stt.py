import asyncio
from urllib.parse import urlsplit, urlunsplit

import httpx
import websockets

from app.config import Settings
from app.contracts import Component, ErrorCode, InputAudio, ModuleError, PCMInputChunk, Transcript
from app.provider_http import http_boundary


class HTTPRecognitionStream:
    def __init__(self, socket, timeout: float):
        self.socket = socket
        self.timeout = timeout

    async def _exchange(self, message: bytes | str) -> Transcript:
        try:
            async with asyncio.timeout(self.timeout):
                await self.socket.send(message)
                response = await self.socket.recv()
            return Transcript.model_validate_json(response)
        except TimeoutError as error:
            raise ModuleError(Component.STT, ErrorCode.TIMEOUT) from error
        except websockets.WebSocketException as error:
            raise ModuleError(Component.STT, ErrorCode.UNAVAILABLE) from error
        except ValueError as error:
            raise ModuleError(Component.STT, ErrorCode.INVALID_RESPONSE) from error

    async def feed(self, chunk: PCMInputChunk) -> Transcript:
        return await self._exchange(chunk.data)

    async def finish(self) -> Transcript:
        return await self._exchange("finish")

    async def close(self):
        await self.socket.close()


class MLXRecognizer:
    def __init__(self, client: httpx.AsyncClient, settings: Settings):
        self.client = client
        self.settings = settings

    @property
    def url(self) -> str:
        return (self.settings.stt_api_url or self.settings.audio_api_url).rstrip("/")

    async def transcribe(self, audio: InputAudio) -> Transcript:
        with http_boundary(Component.STT):
            response = await self.client.post(
                f"{self.url}/audio/transcriptions",
                files={"file": ("question.wav", audio.data, "audio/wav")},
                data={"model": self.settings.stt_model, "language": "ru", "response_format": "json"},
                timeout=self.settings.audio_timeout,
            )
            response.raise_for_status()
            return Transcript(text=response.json()["text"])

    async def open_stream(self) -> HTTPRecognitionStream:
        parts = urlsplit(self.url)
        path = parts.path + "/audio/transcriptions/stream"
        url = urlunsplit(("wss" if parts.scheme == "https" else "ws", parts.netloc, path, "", ""))
        try:
            socket = await websockets.connect(url, open_timeout=10, max_size=100_000, close_timeout=2)
            return HTTPRecognitionStream(socket, self.settings.audio_timeout)
        except TimeoutError as error:
            raise ModuleError(Component.STT, ErrorCode.TIMEOUT) from error
        except (OSError, websockets.WebSocketException) as error:
            raise ModuleError(Component.STT, ErrorCode.UNAVAILABLE) from error
