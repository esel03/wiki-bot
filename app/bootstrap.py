"""Composition root. Changing providers requires changing only their construction here."""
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


def build_services(client: httpx.AsyncClient, settings: Settings) -> Services:
    return Services(
        stt=MLXRecognizer(client, settings),
        tts=MLXSynthesizer(client, settings),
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
