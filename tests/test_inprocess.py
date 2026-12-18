"""API 없이 같은 프로세스에서 도는 백엔드가 FastAPI 앱과 같은 응답을 내는지 확인한다."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pill_serving.api import create_app
from pill_serving.config import Settings
from pill_serving.inprocess import InProcessBackend
from pill_serving.model_fetch import ensure_model, model_url


def settings_for(model_dir: Path, **kwargs) -> Settings:
    return Settings(
        model_path=model_dir / "model.onnx", class_mapping_path=model_dir / "class_mapping.json", **kwargs
    )


def test_same_response_as_api(model_dir, png_bytes):
    settings = settings_for(model_dir)
    backend = InProcessBackend(settings, fetch=False)
    with TestClient(create_app(settings)) as client:
        api_health = client.get("/health").json()
        api_model = client.get("/model").json()
        api_pred = client.post("/predict", files={"file": ("a.png", png_bytes, "image/png")}).json()

    assert backend.get("/health") == (200, api_health)
    assert backend.get("/model") == (200, api_model)

    status, pred = backend.predict(png_bytes)
    assert status == 200
    pred.pop("timing")
    api_pred.pop("timing")
    assert pred == api_pred


def test_errors_match_api_status_codes(model_dir, tmp_path):
    backend = InProcessBackend(settings_for(model_dir, max_upload_mb=0.001), fetch=False)
    assert backend.predict(b"")[0] == 400
    assert backend.predict(b"not an image")[0] == 400
    assert backend.predict(b"x" * 2000)[0] == 413

    missing = InProcessBackend(Settings(model_path=tmp_path / "none.onnx"), fetch=False)
    status, health = missing.get("/health")
    assert status == 200 and health["model_loaded"] is False and "FileNotFoundError" in health["detail"]
    assert missing.get("/model")[0] == 503
    assert missing.predict(b"x")[0] == 503


def test_ensure_model_skips_without_repo_or_when_present(model_dir, tmp_path):
    assert "HF_MODEL_REPO" in ensure_model({"MODEL_PATH": str(tmp_path / "m.onnx")})
    assert "이미 있음" in ensure_model({"MODEL_PATH": str(model_dir / "model.onnx"), "HF_MODEL_REPO": "a/b"})


def test_model_url():
    assert model_url("user/repo", "model.onnx") == "https://huggingface.co/user/repo/resolve/main/model.onnx"


def test_web_app_local_backend_without_model(monkeypatch, tmp_path):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("PILL_BACKEND", "local")
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "none.onnx"))
    monkeypatch.delenv("HF_MODEL_REPO", raising=False)
    app = Path(__file__).resolve().parent.parent / "web" / "streamlit_app.py"
    at = AppTest.from_file(str(app), default_timeout=30).run()

    assert not at.exception
    assert any("모델이 로드되지 않았습니다" in e.value for e in at.sidebar.error)
