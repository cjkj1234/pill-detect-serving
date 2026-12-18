#!/bin/sh
# Hugging Face Space 저장소에 올릴 파일을 한 폴더에 모은다.
#   sh scripts/build_space.sh [출력 폴더]   (기본: outputs/space)
# Space 저장소는 루트의 README.md(앞머리 설정)와 Dockerfile을 읽으므로
# space/README.md와 space/Dockerfile을 루트로 옮겨 담는다. 모델 파일은 담지 않는다.
set -e

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-"$ROOT/outputs/space"}

rm -rf "$OUT"
mkdir -p "$OUT/space" "$OUT/models"

cp "$ROOT/pyproject.toml" "$ROOT/uv.lock" "$OUT/"
cp -R "$ROOT/src" "$ROOT/web" "$ROOT/.streamlit" "$OUT/"
cp "$ROOT/space/fetch_model.py" "$ROOT/space/start.sh" "$OUT/space/"
cp "$ROOT/space/Dockerfile" "$OUT/Dockerfile"
cp "$ROOT/space/README.md" "$OUT/README.md"
cp "$ROOT/models/class_mapping.json" "$OUT/models/"
find "$OUT" -name __pycache__ -type d -prune -exec rm -rf {} +

echo "Space 파일: $OUT"
