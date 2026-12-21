"""Composition root. Changing providers requires changing only their construction here."""
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

import httpx

from app.config import Settings
from app.contracts import DetectorFactory
from app.dialogue import Dialogue
from app.llm import LlamaCpp
from app.prompts import Prompts
from app.session import Services
from app.stt import MLXRecognizer
from app.tts import MLXSynthesizer
from app.wikipedia import Wikipedia
from app.turn_detector import AcousticTurnDetector
from app.vad import SileroModel


@asynccontextmanager
async def build_services(client: httpx.AsyncClient, settings: Settings) -> AsyncIterator[Services]:
    async with AsyncExitStack() as stack:
        if settings.tts_provider == "speechkit":
            import grpc
            from yandex.cloud.ai.tts.v3.tts_service_pb2_grpc import SynthesizerStub
            from app.speechkit_tts import SPEECHKIT_ADDRESS, SpeechKitSynthesizer

            channel = await stack.enter_async_context(grpc.aio.secure_channel(
                SPEECHKIT_ADDRESS, grpc.ssl_channel_credentials(),
            ))
            tts = SpeechKitSynthesizer(settings, SynthesizerStub(channel))
        else:
            tts = MLXSynthesizer(client, settings)
        yield Services(
            stt=MLXRecognizer(client, settings),
            tts=tts,
            dialogue=Dialogue(
                LlamaCpp(client, settings, Prompts(settings.prompts_dir)),
                Wikipedia(client, settings),
                settings.history_turns,
            ),
        )


def build_detector_factory(settings: Settings) -> DetectorFactory:
    if settings.vad_provider != "silero":
        raise ValueError(f"Unsupported VAD provider: {settings.vad_provider}")
    model = SileroModel(settings.vad_model_path)
    return lambda: AcousticTurnDetector(model.create(), settings)
