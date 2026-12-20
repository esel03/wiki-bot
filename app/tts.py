import httpx

from app.config import Settings
from app.contracts import Component, OutputAudio, SpeechRequest
from app.provider_http import http_boundary


class MLXSynthesizer:
    def __init__(self, client: httpx.AsyncClient, settings: Settings):
        self.client = client
        self.settings = settings

    async def synthesize(self, request: SpeechRequest) -> OutputAudio:
        with http_boundary(Component.TTS):
            response = await self.client.post(
                f"{(self.settings.tts_api_url or self.settings.audio_api_url).rstrip('/')}/audio/speech",
                json={
                    "model": self.settings.tts_model, "input": request.text,
                    "voice": self.settings.tts_voice, "lang_code": "Russian", "response_format": "wav",
                },
                timeout=self.settings.audio_timeout,
            )
            response.raise_for_status()
            return OutputAudio(data=response.content)
