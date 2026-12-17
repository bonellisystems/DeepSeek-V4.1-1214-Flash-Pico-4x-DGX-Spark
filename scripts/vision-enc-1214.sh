#!/usr/bin/env bash
# Optional isolated vision encoder sidecar for DeepSeek-V4.1-Flash-1214 on 127.0.0.1:18951.
# Text serving does not require this container.
# First build the compact ~971 MB vision bundle with scripts/extract_vision_1214.py,
# and build the Docker image with: docker build -f vision.Dockerfile -t dsgx10-vision:v2 .
set -euo pipefail

DATA_DIR="${DATA_DIR:-$HOME/ds1214}"
VISION_CKPT="${VISION_CKPT:-$DATA_DIR/vision-ckpt}"
VISION_APP="${VISION_APP:-$DATA_DIR/pico/ds41f-4xgx10-switchless/tools/vision}"
VISION_PORT="${VISION_PORT:-18951}"
VISION_IMAGE="${VISION_IMAGE:-dsgx10-vision:v2}"
CONTAINER_NAME="${CONTAINER_NAME:-ds1214-vision}"

if [ ! -f "$VISION_CKPT/model.safetensors.index.json" ]; then
  echo "ERROR: $VISION_CKPT missing. Run scripts/extract_vision_1214.py --src $DATA_DIR/hf-official --dst $VISION_CKPT first."
  exit 1
fi

if [ ! -f "$VISION_APP/vision_encoder.py" ]; then
  echo "ERROR: $VISION_APP/vision_encoder.py not found. Set VISION_APP or clone/patch Pico under $DATA_DIR/pico."
  exit 1
fi

if docker ps --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  echo "$CONTAINER_NAME already running"
  exit 0
fi

docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
docker run -d --name "$CONTAINER_NAME" --restart unless-stopped --gpus all --net=host --memory=6g \
  -e VISION_PRELOAD=1 \
  -v "$VISION_CKPT:/model:ro" \
  -v "$VISION_APP:/app:ro" \
  "$VISION_IMAGE" \
  python3 /app/vision_encoder.py --host 127.0.0.1 --port "$VISION_PORT" --model /model

for _ in $(seq 1 90); do
  if docker logs "$CONTAINER_NAME" 2>&1 | grep -q "loaded "; then
    docker logs "$CONTAINER_NAME" 2>&1 | grep "loaded "
    echo "$CONTAINER_NAME ready on 127.0.0.1:$VISION_PORT"
    exit 0
  fi
  if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
    docker logs "$CONTAINER_NAME" 2>&1 | tail -n 40
    exit 1
  fi
  sleep 2
done
echo "Timed out waiting for $CONTAINER_NAME"
exit 1
