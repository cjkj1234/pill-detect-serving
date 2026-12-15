"""API 서버 없이 같은 프로세스에서 모델을 돌리는 백엔드.

Streamlit Community Cloud처럼 프로세스 하나만 띄울 수 있는 곳에서 웹 앱이 쓴다
(PILL_BACKEND=local). FastAPI 앱과 같은 응답(dict)과 같은 상태 코드를 돌려주므로
웹 앱은 어느 쪽을 쓰는지 몰라도 된다.
"""

from __future__ import annotations

from .config import Settings
from .detector import Detector
from .model_fetch import ensure_model
from .preprocess import InvalidImageError, load_image
from .responses import model_info, to_response


class InProcessBackend:
    def __init__(self, settings: Settings | None = None, fetch: bool = True) -> None:
        self.settings = settings or Settings.from_env()
        self.fetch_message = ensure_model() if fetch else None
        self.detector: Detector | None = None
        self.load_error: str | None = None
        try:
            self.detector = Detector.from_settings(self.settings)
        except Exception as exc:  # api.py와 같이: 모델이 없어도 앱은 뜨고 원인을 알린다
            self.load_error = f"{type(exc).__name__}: {exc}"
            if self.fetch_message:
                self.load_error += f" / {self.fetch_message}"

    def get(self, path: str) -> tuple[int, dict]:
        if path == "/health":
            loaded = self.detector is not None
            return 200, {"status": "ok", "model_loaded": loaded, "detail": None if loaded else self.load_error}
        if path == "/model":
            if self.detector is None:
                return 503, {"detail": f"모델이 로드되지 않았습니다: {self.load_error}"}
            return 200, model_info(self.detector, self.settings).model_dump(mode="json")
        return 404, {"detail": "Not Found"}

    def predict(self, data: bytes) -> tuple[int, dict]:
        if self.detector is None:
            return 503, {"detail": f"모델이 로드되지 않았습니다: {self.load_error}"}
        if len(data) > self.settings.max_upload_bytes:
            return 413, {"detail": f"파일이 너무 큽니다 (최대 {self.settings.max_upload_mb:g}MB)."}
        if not data:
            return 400, {"detail": "빈 파일입니다."}
        try:
            image = load_image(data)
        except InvalidImageError as exc:
            return 400, {"detail": str(exc)}
        return 200, to_response(self.detector.predict(image)).model_dump(mode="json")
