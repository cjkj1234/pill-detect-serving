"""시작할 때 Hugging Face 모델 저장소에서 ONNX 모델을 받아 온다.

가중치는 공개 저장소나 이미지에 넣지 않고 비공개 모델 저장소에 두고, 배포 환경의 비밀값(HF_TOKEN)으로 받는다.
그래서 방문자는 데모를 써 볼 수 있지만 가중치 파일은 내려받을 수 없다.

환경 변수
    HF_MODEL_REPO      모델 저장소 (예: user/pill-detect-model). 없으면 아무것도 하지 않는다.
    HF_MODEL_FILE      저장소 안의 파일 이름 (기본 model.onnx)
    HF_MODEL_REVISION  브랜치나 커밋 (기본 main)
    HF_TOKEN           비공개 저장소를 읽을 토큰
    MODEL_PATH         저장할 위치 (기본 models/model.onnx). 이미 있으면 받지 않는다.

    python -m pill_serving.model_fetch

받지 못해도 예외를 내지 않고 이유를 돌려준다. 그러면 서빙 쪽이 모델 없이 뜨고 원인을 /health로 알린다.
"""

from __future__ import annotations

import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

CHUNK = 1024 * 1024


def model_url(repo: str, filename: str, revision: str = "main") -> str:
    return (
        f"https://huggingface.co/{repo}/resolve/"
        f"{urllib.parse.quote(revision, safe='')}/{urllib.parse.quote(filename)}"
    )


def download(url: str, dest: Path, token: str | None = None) -> int:
    request = urllib.request.Request(url)
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    size = 0
    with urllib.request.urlopen(request, timeout=60) as response, tmp.open("wb") as out:
        while chunk := response.read(CHUNK):
            out.write(chunk)
            size += len(chunk)
    tmp.replace(dest)  # 다 받은 뒤에만 MODEL_PATH에 놓는다 (반쯤 받은 파일을 읽지 않게)
    return size


def ensure_model(environ: dict[str, str] | None = None) -> str:
    """MODEL_PATH에 모델이 없으면 HF_MODEL_REPO에서 받는다. 무슨 일이 있었는지 한 줄로 돌려준다."""
    env = os.environ if environ is None else environ
    dest = Path(env.get("MODEL_PATH", "models/model.onnx"))
    repo = env.get("HF_MODEL_REPO", "").strip()
    if dest.exists():
        return f"{dest} 이미 있음, 받지 않음"
    if not repo:
        return "HF_MODEL_REPO가 없어 모델을 받지 않음"

    filename = env.get("HF_MODEL_FILE", "model.onnx")
    revision = env.get("HF_MODEL_REVISION", "main")
    token = env.get("HF_TOKEN") or None
    try:
        size = download(model_url(repo, filename, revision), dest, token)
    except urllib.error.HTTPError as exc:
        hint = " (비공개 저장소라면 HF_TOKEN을 확인하세요)" if exc.code in (401, 403, 404) else ""
        return f"{repo}/{filename} 받기 실패: HTTP {exc.code}{hint}"
    except (urllib.error.URLError, OSError) as exc:
        return f"{repo}/{filename} 받기 실패: {exc}"
    return f"{repo}/{filename}@{revision} → {dest} ({size / 1e6:.1f}MB)"


def main() -> int:
    print(f"[model_fetch] {ensure_model()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
