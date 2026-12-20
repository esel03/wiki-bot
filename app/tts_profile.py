"""Developer-owned TTS configuration independent of the conversation contract."""
import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.config import ROOT


class ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelSpec(ConfigModel):
    engine: Literal["qwen", "faster_qwen", "http"]
    model: str
    mode: Literal["custom", "clone", "design"] = "custom"
    supports_instruct: bool = False
    endpoint: str = ""
    api_key_env: str = ""

    @property
    def streaming(self) -> bool:
        return self.engine == "faster_qwen"


class VoiceProfile(ConfigModel):
    model: str
    voice: str = ""
    language: str = "Russian"
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    instruct: str = ""
    reference_audio: str = ""
    reference_text: str = ""
    x_vector_only: bool = False


class ProfileFile(ConfigModel):
    active: str
    profiles: dict[str, VoiceProfile]


class ModelCatalog(ConfigModel):
    models: dict[str, ModelSpec]


class ActiveVoice(ConfigModel):
    name: str
    profile: VoiceProfile
    model: ModelSpec
    reference_path: Path | None = None


def read_config(directory: Path, name: str):
    local = directory / f"{name}.toml"
    path = local if local.is_file() else directory / f"{name}.example.toml"
    with path.open("rb") as file:
        return tomllib.load(file)


def load_voice(directory: Path | None = None) -> ActiveVoice:
    directory = (directory or Path(os.environ.get("TTS_CONFIG_DIR", ROOT / "config"))).resolve()
    profiles = ProfileFile.model_validate(read_config(directory, "tts"))
    catalog = ModelCatalog.model_validate(read_config(directory, "tts-models"))
    if profiles.active not in profiles.profiles:
        raise ValueError(f"Unknown TTS profile: {profiles.active}")
    profile = profiles.profiles[profiles.active]
    if profile.model not in catalog.models:
        raise ValueError(f"Unknown TTS model: {profile.model}")
    model = catalog.models[profile.model]
    if not model.model.strip() or not profile.language.strip():
        raise ValueError("TTS model and language are required")
    if profile.instruct.strip() and not model.supports_instruct:
        raise ValueError("Selected model does not support instructions")
    reference = None
    if model.engine == "http" and (
        model.mode != "custom" or not model.endpoint.startswith(("http://", "https://"))
    ):
        raise ValueError("HTTP provider needs a speaker and an HTTP(S) speech endpoint")
    if model.mode == "custom" and not profile.voice.strip():
        raise ValueError("CustomVoice requires a speaker")
    if model.mode == "design" and not profile.instruct.strip():
        raise ValueError("VoiceDesign requires an instruction")
    if model.mode == "clone":
        if not profile.reference_audio.strip():
            raise ValueError("Voice clone requires reference_audio")
        reference = (directory / profile.reference_audio).resolve()
        if not reference.is_relative_to(directory) or not reference.is_file():
            raise ValueError("Clone sample must be an existing file inside the TTS config directory")
        if reference.stat().st_size > 20_000_000 or reference.suffix.lower() not in (".wav", ".flac", ".mp3"):
            raise ValueError("Reference must be WAV, FLAC or MP3 and at most 20 MB")
        if not profile.x_vector_only and not profile.reference_text.strip():
            raise ValueError("Provide the exact reference transcript or enable x_vector_only")
    elif profile.reference_audio or profile.reference_text or profile.x_vector_only:
        raise ValueError("Reference audio is only supported by Base voice cloning models")
    return ActiveVoice(name=profiles.active, profile=profile, model=model, reference_path=reference)
