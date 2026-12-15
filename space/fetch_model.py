#!/usr/bin/env python3
"""Hugging Face Space가 시작할 때 비공개 모델 저장소에서 ONNX 모델을 받아 온다.

가중치는 공개 Space 이미지에 넣지 않고, 비공개 모델 저장소에 두고 Space 비밀값(HF_TOKEN)으로 받는다.
그래서 방문자는 데모를 써 볼 수 있지만 가중치 파일은 내려받을 수 없다.

환경 변수
    HF_MODEL_REPO   모델 저장소 (예: user/pill-detect-model). 없으면 아무것도 하지 않는다.
    HF_MODEL_FILE   저장소 안의 파일 이름 (기본 model.onnx)
    HF_MODEL_REVISION  브랜치나 커밋 (기본 main)
    HF_TOKEN        비공개 저장소를 읽을 토큰 (Space Settings → Variables and secrets)
    MODEL_PATH      저장할 위치 (기본 models/model.onnx). 이미 있으면 받지 않는다.

받지 못해도 종료 코드는 0이다. API는 모델 없이 뜨고 /health가 model_loaded=false와 이유를 알려 준다.
"""

from __future__ import annotations

import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

CHUNK = 1024 * 1024


def model_url(repo: str, filename: str, revision: str) -> str:
    quoted = urllib.parse.quote(filename)
    return f"https://huggingface.co/{repo}/resolve/{urllib.parse.quote(revision, safe='')}/{quoted}"


def download(url: str, dest: Path, token: str | None) -> int:
    request = urllib.request.Request(url)
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    with urllib.request.urlopen(request, timeout=60) as response, tmp.open("wb") as out:
        while chunk := response.read(CHUNK):
            out.write(chunk)
            size += len(chunk)
    tmp.replace(dest)  # 다 받은 뒤에만 MODEL_PATH에 놓는다 (반쯤 받은 파일을 읽지 않게)
    return size


def main() -> int:
    dest = Path(os.environ.get("MODEL_PATH", "models/model.onnx"))
    repo = os.environ.get("HF_MODEL_REPO", "").strip()
    if dest.exists():
        print(f"[fetch_model] {dest} 이미 있음, 받지 않음")
        return 0
    if not repo:
        print("[fetch_model] HF_MODEL_REPO가 없어 모델을 받지 않음 (API는 model_loaded=false로 뜸)")
        return 0

    filename = os.environ.get("HF_MODEL_FILE", "model.onnx")
    revision = os.environ.get("HF_MODEL_REVISION", "main")
    token = os.environ.get("HF_TOKEN") or None
    url = model_url(repo, filename, revision)
    print(f"[fetch_model] {repo}/{filename}@{revision} → {dest}")
    try:
        size = download(url, dest, token)
    except urllib.error.HTTPError as exc:
        hint = " (비공개 저장소라면 HF_TOKEN 비밀값을 확인하세요)" if exc.code in (401, 403, 404) else ""
        print(f"[fetch_model] 실패: HTTP {exc.code}{hint}", file=sys.stderr)
        return 0
    except (urllib.error.URLError, OSError) as exc:
        print(f"[fetch_model] 실패: {exc}", file=sys.stderr)
        return 0
    print(f"[fetch_model] 완료: {size / 1e6:.1f}MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
