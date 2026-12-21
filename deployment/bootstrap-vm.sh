#!/usr/bin/env bash
# Bootstrap or update Wiki Voice on an Ubuntu NVIDIA GPU VM.
# Usage: sudo bash bootstrap-vm.sh PUBLIC_IPV4
set -euo pipefail

public_ip="${1:?Usage: bootstrap-vm.sh PUBLIC_IPV4}"
repo=https://github.com/esel03/wiki-bot.git
project=/opt/wiki-bot
models=/opt/wiki-models
gguf="$models/gigachat4-q4_k_m.gguf"
gguf_url=https://huggingface.co/ai-sage/GigaChat4-37B-A4B-GGUF/resolve/833bd9ec0f37a08bb16f142a915092cc27f8df72/GigaChat4-37B-A4B-Q4_K_M/GigaChat4-37B-A4B-Q4_K_M.gguf
gguf_sha=3b7f827a5f5e8bfdd9ee34c7c4ef15e8e833161b3fec481619c15b6d1457dd0f

if [[ $EUID -ne 0 ]]; then
    printf 'Run this script as root.\n' >&2
    exit 1
fi

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends git curl ca-certificates gnupg nginx python3 python3-venv
python3 -c 'import ipaddress,sys; ipaddress.IPv4Address(sys.argv[1])' "$public_ip"

# GPU cloud images already include their host-specific NVIDIA driver.
# CUDA user-space libraries and compiler are delivered by the Docker images.
if ! nvidia-smi >/dev/null 2>&1; then
    printf 'The NVIDIA host driver is unavailable. Use an Ubuntu GPU VM image with the provider driver installed.\n' >&2
    exit 1
fi

if ! command -v docker >/dev/null; then
    apt-get install -y docker.io
fi
if ! docker compose version >/dev/null 2>&1; then
    apt-get install -y docker-compose-v2
fi
systemctl enable --now docker nginx

if ! command -v nvidia-ctk >/dev/null; then
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
        | gpg --batch --yes --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
        | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#' \
        > /etc/apt/sources.list.d/nvidia-container-toolkit.list
    apt-get update
    apt-get install -y nvidia-container-toolkit
fi
if ! docker info --format '{{range $name, $runtime := .Runtimes}}{{println $name}}{{end}}' | grep -qx nvidia; then
    nvidia-ctk runtime configure --runtime=docker
    systemctl restart docker
fi

install -d -m 755 "$models/huggingface"
if [[ ! -d "$project/.git" ]]; then
    git clone --branch main "$repo" "$project"
else
    git -C "$project" pull --ff-only
fi

cd "$project"
if [[ ! -e .env ]]; then
    umask 077
    printf 'WIKI_USER_AGENT=%s\n' "${WIKI_USER_AGENT:-WikiVoice/0.1 (https://github.com/esel03/wiki-bot)}" > .env
    umask 022
fi
speechkit_env="${SPEECHKIT_ENV_FILE:-/root/.wiki-speechkit.env}"
if [[ -f "$speechkit_env" && ! -e .env.speechkit ]]; then
    install -m 600 "$speechkit_env" .env.speechkit
fi
bash deployment/apply-tts-config.sh --check

export CUDA_ARCHITECTURES
CUDA_ARCHITECTURES="$(nvidia-smi --id=0 --query-gpu=compute_cap --format=csv,noheader | tr -d '.[:space:]')"
if [[ ! "$CUDA_ARCHITECTURES" =~ ^[0-9]+$ ]]; then
    printf 'Could not determine GPU compute capability.\n' >&2
    exit 1
fi
printf 'Building llama.cpp for CUDA architecture %s\n' "$CUDA_ARCHITECTURES"

verify_gguf() {
    printf '%s  %s\n' "$gguf_sha" "$1" | sha256sum --check --status
}
if [[ ! -f "$gguf" ]]; then
    if [[ ! -f "$gguf.part" ]] || [[ "$(stat -c %s "$gguf.part")" -lt 23253069824 ]]; then
        curl --fail --location --retry 5 --retry-delay 3 --continue-at - \
            --output "$gguf.part" "$gguf_url"
    fi
    verify_gguf "$gguf.part"
    mv "$gguf.part" "$gguf"
else
    verify_gguf "$gguf"
fi
printf 'GigaChat4 GGUF checksum verified.\n'

certbot_bin=/opt/wiki-certbot/bin/certbot
if [[ ! -x "$certbot_bin" ]]; then
    python3 -m venv /opt/wiki-certbot
    /opt/wiki-certbot/bin/pip install certbot==5.12.1
fi

CERTBOT_BIN="$certbot_bin" bash deployment/setup-https.sh "$public_ip"
docker compose build llm stt
docker compose up -d --wait --wait-timeout 1800 llm stt
bash deployment/apply-tts-config.sh --build
docker compose ps
curl --fail --silent --show-error "https://$public_ip/health"
printf '\nWiki Voice is ready at https://%s\n' "$public_ip"
