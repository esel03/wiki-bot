"""Composition root. Changing providers requires changing only their construction here."""
import httpx

from app.config import Settings
from app.dialogue import Dialogue
from app.llm import LlamaCpp
from app.prompts import Prompts
from app.session import Services
from app.stt import MLXRecognizer
from app.tts import MLXSynthesizer
from app.wikipedia import Wikipedia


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
