from collections.abc import AsyncIterator

import httpx

from app.config import Settings
from app.contracts import Component, ErrorCode, ModuleError, OutputAudio, PCMOutputChunk, SpeechRequest
from app.provider_http import http_boundary


class MLXSynthesizer:
    def __init__(self, client: httpx.AsyncClient, settings: Settings):
        self.client = client
        self.settings = settings

    @property
    def url(self) -> str:
        return (self.settings.tts_api_url or self.settings.audio_api_url).rstrip("/")

    def payload(self, request: SpeechRequest) -> dict:
        return {
            "model": self.settings.tts_model, "input": request.text,
            "voice": self.settings.tts_voice, "lang_code": "Russian", "response_format": "wav",
        }

    async def synthesize(self, request: SpeechRequest) -> OutputAudio:
        with http_boundary(Component.TTS):
            response = await self.client.post(
                f"{self.url}/audio/speech", json=self.payload(request), timeout=self.settings.audio_timeout,
            )
            response.raise_for_status()
            return OutputAudio(data=response.content)

    async def stream(self, request: SpeechRequest) -> AsyncIterator[PCMOutputChunk]:
        with http_boundary(Component.TTS):
            async with self.client.stream(
                "POST", f"{self.url}/audio/speech/stream",
                json={"input": request.text}, timeout=self.settings.audio_timeout,
            ) as response:
                response.raise_for_status()
                if (
                    response.headers.get("X-Audio-Format") != "pcm_s16le"
                    or response.headers.get("X-Audio-Sample-Rate") != "24000"
                    or response.headers.get("X-Audio-Channels") != "1"
                ):
                    raise ModuleError(Component.TTS, ErrorCode.INVALID_RESPONSE)
                async for data in response.aiter_bytes(chunk_size=4096):
                    yield PCMOutputChunk(data)
