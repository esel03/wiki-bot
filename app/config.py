from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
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
    tts_provider: Literal["qwen", "speechkit"] = "qwen"
    yc_speechkit_api_key: SecretStr | None = None
    speechkit_tts_model: Literal["general"] = "general"
    speechkit_tts_voice: str = "masha"
    speechkit_tts_role: str = "friendly"
    speechkit_tts_speed: float = Field(default=1.0, ge=0.1, le=3.0)
    speechkit_tts_pitch_shift: float = Field(default=0.0, ge=-1000, le=1000)
    speechkit_tts_remote_sample_rate: int = 24000
    speechkit_tts_timeout: float = Field(default=60, gt=0)
    speechkit_tts_max_concurrent: int = Field(default=8, ge=1)
    speechkit_voices_path: Path = ROOT / "config/speechkit-voices.toml"
    audio_timeout: float = Field(default=240, gt=0)
    stream_audio: bool = False
    stream_answer: bool = False
    server_vad: bool = False
    barge_in_enabled: bool = True
    vad_provider: str = "silero"
    vad_model_path: Path = ROOT / "config/vad-assets/silero_vad_v5.onnx"
    vad_speech_threshold: float = Field(default=0.6, gt=0, le=1)
    vad_end_threshold: float = Field(default=0.35, ge=0, lt=1)
    vad_barge_in_threshold: float = Field(default=0.7, gt=0, le=1)
    vad_min_speech_ms: int = Field(default=250, ge=32, le=1000)
    vad_end_silence_ms: int = Field(default=1800, ge=64, le=5000)
    vad_pre_roll_ms: int = Field(default=500, ge=0, le=900)
    llm_api_url: str = "http://127.0.0.1:8080/v1"
    llm_model: str = "gigachat4"
    llm_timeout: float = Field(default=180, gt=0)
    wiki_user_agent: str = "WikiVoice/0.1 (local interactive Wikipedia reader)"
    wiki_timeout: float = Field(default=12, gt=0)
    max_audio_bytes: int = Field(default=MAX_INPUT_BYTES, gt=44, le=MAX_INPUT_BYTES)
    max_question_chars: int = Field(default=MAX_QUESTION_CHARS, gt=0, le=MAX_QUESTION_CHARS)
    history_turns: int = Field(default=12, gt=0)
    prompts_dir: Path = ROOT / "prompts"

    @field_validator("speechkit_tts_remote_sample_rate")
    @classmethod
    def valid_speechkit_rate(cls, value: int) -> int:
        if value not in (8000, 16000, 22050, 24000, 48000):
            raise ValueError("Unsupported SpeechKit sample rate")
        return value
