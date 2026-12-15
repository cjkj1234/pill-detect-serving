"""탐지 결과·모델 정보를 API 응답 스키마로 바꾼다.

FastAPI 앱(api.py)과 API 없이 같은 프로세스에서 돌리는 백엔드(inprocess.py)가 같은 응답을 내도록
여기 한 곳에서 만든다.
"""

from __future__ import annotations

from . import DISCLAIMER
from .config import Settings
from .detector import Detector, PredictionResult
from .schemas import Box, Candidate, Detection, ImageInfo, ModelInfo, PredictResponse, Timing


def to_response(result: PredictionResult) -> PredictResponse:
    return PredictResponse(
        image=ImageInfo(width=result.width, height=result.height),
        detections=[
            Detection(
                box=Box(x1=d.box[0], y1=d.box[1], x2=d.box[2], y2=d.box[3]),
                score=d.score,
                class_id=d.pill.class_id,
                category_id=d.pill.category_id,
                name=d.pill.name,
                candidates=[
                    Candidate(
                        class_id=c.pill.class_id,
                        category_id=c.pill.category_id,
                        name=c.pill.name,
                        prob=c.prob,
                    )
                    for c in d.candidates
                ],
            )
            for d in result.detections
        ],
        timing=Timing(
            preprocess_ms=result.timing_ms["preprocess"],
            inference_ms=result.timing_ms["inference"],
            postprocess_ms=result.timing_ms["postprocess"],
            total_ms=result.timing_ms["total"],
        ),
        disclaimer=DISCLAIMER,
    )


def model_info(detector: Detector, settings: Settings) -> ModelInfo:
    return ModelInfo(
        model_file=detector.model_path.name,
        input_size=detector.input_size,
        num_classes=len(detector.classes),
        providers=detector.providers,
        conf_threshold=settings.conf_threshold,
        iou_threshold=settings.iou_threshold,
        max_detections=settings.max_detections,
        class_agnostic_nms=settings.class_agnostic_nms,
        disclaimer=DISCLAIMER,
    )
