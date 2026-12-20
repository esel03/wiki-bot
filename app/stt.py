import httpx

from app.config import Settings
from app.contracts import Component, InputAudio, Transcript
from app.provider_http import http_boundary


class MLXRecognizer:
    def __init__(self, client: httpx.AsyncClient, settings: Settings):
        self.client = client
        self.settings = settings

    async def transcribe(self, audio: InputAudio) -> Transcript:
        with http_boundary(Component.STT):
            response = await self.client.post(
                f"{(self.settings.stt_api_url or self.settings.audio_api_url).rstrip('/')}/audio/transcriptions",
                files={"file": ("question.wav", audio.data, "audio/wav")},
                data={"model": self.settings.stt_model, "language": "ru", "response_format": "json"},
                timeout=self.settings.audio_timeout,
            )
            response.raise_for_status()
            return Transcript(text=response.json()["text"])
