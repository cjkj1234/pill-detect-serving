"""FastAPI 서빙 앱.

    uvicorn pill_serving.api:app --host 0.0.0.0 --port 8000

모델 파일이 없어도 서버는 뜬다. /health가 model_loaded=false와 이유를 알려주고,
/predict는 503을 돌려준다. (docker compose에서 모델을 아직 넣지 않았을 때 원인을 바로 알 수 있게)
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from . import DISCLAIMER, __version__
from .config import Settings
from .detector import Detector
from .preprocess import InvalidImageError, load_image
from .responses import model_info as build_model_info
from .responses import to_response as _to_response
from .schemas import HealthResponse, ModelInfo, PredictResponse

logger = logging.getLogger("pill_serving")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.detector = None
        app.state.load_error = None
        try:
            app.state.detector = Detector.from_settings(settings)
        except Exception as exc:  # 모델 파일 없음·형식 오류·클래스 수 불일치 등 — 서버는 띄우고 원인을 /health로 알린다
            app.state.load_error = f"{type(exc).__name__}: {exc}"
            logger.warning("모델 로드 실패: %s", app.state.load_error)
        yield

    app = FastAPI(
        title="PillDetect Serving",
        version=__version__,
        description="YOLO11 알약 탐지 모델(ONNX)을 서빙하는 API. " + DISCLAIMER,
        lifespan=lifespan,
    )

    def get_detector(request: Request) -> Detector:
        detector = request.app.state.detector
        if detector is None:
            raise HTTPException(status_code=503, detail=f"모델이 로드되지 않았습니다: {request.app.state.load_error}")
        return detector

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        loaded = request.app.state.detector is not None
        return HealthResponse(status="ok", model_loaded=loaded, detail=None if loaded else request.app.state.load_error)

    @app.get("/model", response_model=ModelInfo)
    def model_info(request: Request) -> ModelInfo:
        return build_model_info(get_detector(request), settings)

    @app.post("/predict", response_model=PredictResponse)
    async def predict(request: Request, file: UploadFile = File(..., description="알약 사진 (PNG/JPEG)")) -> PredictResponse:
        detector = get_detector(request)

        data = await file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(status_code=413, detail=f"파일이 너무 큽니다 (최대 {settings.max_upload_mb:g}MB).")
        if not data:
            raise HTTPException(status_code=400, detail="빈 파일입니다.")

        try:
            image = load_image(data)
        except InvalidImageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        # ONNX Runtime 추론은 CPU 작업이라 이벤트 루프를 막지 않도록 스레드풀에서 실행한다.
        result = await run_in_threadpool(detector.predict, image)
        return _to_response(result)

    return app


app = create_app()
