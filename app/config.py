from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.contracts import MAX_INPUT_BYTES, MAX_QUESTION_CHARS

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    audio_api_url: str = "http://127.0.0.1:8001/v1"
    stt_api_url: str = ""
    tts_api_url: str = ""
    stt_model: str = "mlx-community/Qwen3-ASR-0.6B-8bit"
    tts_model: str = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit"
    tts_voice: str = "Ryan"
    audio_timeout: float = Field(default=240, gt=0)
    stream_audio: bool = False
    stream_answer: bool = False
    llm_api_url: str = "http://127.0.0.1:8080/v1"
    llm_model: str = "gigachat4"
    llm_timeout: float = Field(default=180, gt=0)
    wiki_user_agent: str = "WikiVoice/0.1 (local interactive Wikipedia reader)"
    wiki_timeout: float = Field(default=12, gt=0)
    max_audio_bytes: int = Field(default=MAX_INPUT_BYTES, gt=44, le=MAX_INPUT_BYTES)
    max_question_chars: int = Field(default=MAX_QUESTION_CHARS, gt=0, le=MAX_QUESTION_CHARS)
    history_turns: int = Field(default=12, gt=0)
    prompts_dir: Path = ROOT / "prompts"
