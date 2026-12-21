#!/usr/bin/env bash
# Apply config/tts.env; keep the local GPU worker optional and reusable.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

mode="${1:-}"
if [[ -n "$mode" && "$mode" != --build && "$mode" != --check ]]; then
    printf 'Usage: bash deployment/apply-tts-config.sh [--build|--check]\n' >&2
    exit 1
fi

docker compose config --quiet
# Only print the provider and presence of the credential, never its value.
read -r provider has_key < <(docker compose config --format json | python3 -c '
import json, sys
env = json.load(sys.stdin)["services"]["web"]["environment"]
print(env.get("TTS_PROVIDER", "qwen"), "yes" if env.get("YC_SPEECHKIT_API_KEY", "").strip() else "no")
')

case "$provider" in
    speechkit)
        if [[ "$has_key" != yes || ! -f .env.speechkit ]]; then
            printf 'SpeechKit requires YC_SPEECHKIT_API_KEY in .env.speechkit.\n' >&2
            exit 1
        fi
        chmod 600 .env.speechkit
        ;;
    qwen) ;;
    *) printf 'Unsupported TTS_PROVIDER: %s\n' "$provider" >&2; exit 1 ;;
esac

if [[ "$mode" == --check ]]; then
    printf 'TTS provider configuration valid: %s\n' "$provider"
    exit 0
fi

if [[ "$mode" == --build ]]; then
    docker compose build web
    if [[ "$provider" == qwen ]]; then
        docker compose --profile qwen-tts build tts
    fi
fi

if [[ "$provider" == qwen ]]; then
    docker compose --profile qwen-tts up -d --wait --wait-timeout 1800 tts
fi

docker compose up -d --no-deps --wait --wait-timeout 120 web

if [[ "$provider" == speechkit ]]; then
    docker compose --profile qwen-tts stop tts
fi
printf 'Active TTS provider: %s\n' "$provider"
