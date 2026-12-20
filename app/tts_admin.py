"""Developer-only CLI, executed in the TTS container; no public admin endpoint."""
import argparse
import json
import sys
from pathlib import Path
import os

import httpx

from app.config import ROOT
from app.contracts import OutputAudio, SpeechRequest
from app.tts_profile import ModelCatalog, ProfileFile, load_voice, read_config


def main():
    parser = argparse.ArgumentParser(description="Inspect or audition the active TTS profile")
    parser.add_argument("command", choices=["list", "validate", "preview"])
    parser.add_argument("--text", default="Привет! Я голосовой собеседник. Расскажи, что тебе интересно.")
    args = parser.parse_args()
    directory = Path(os.environ.get("TTS_CONFIG_DIR", ROOT / "config"))
    if args.command == "list":
        models = ModelCatalog.model_validate(read_config(directory, "tts-models"))
        profiles = ProfileFile.model_validate(read_config(directory, "tts"))
        print("Active profile:", profiles.active)
        print("Profiles:", ", ".join(profiles.profiles))
        for name, model in models.models.items():
            print(f"{name}: {model.engine}, {model.mode}, streaming={model.streaming}, instructions={model.supports_instruct}")
        return
    active = load_voice(directory)
    if args.command == "validate":
        print(json.dumps({"profile": active.name, "model": active.model.model, "mode": active.model.mode,
                          "speed": active.profile.speed, "streaming": active.model.streaming,
                          "reference": str(active.reference_path) if active.reference_path else None},
                         ensure_ascii=False))
        return
    request = SpeechRequest(text=args.text)
    response = httpx.post("http://127.0.0.1:8001/v1/audio/speech", json={"input": request.text}, timeout=240)
    response.raise_for_status()
    sys.stdout.buffer.write(OutputAudio(response.content).data)


if __name__ == "__main__":
    main()
