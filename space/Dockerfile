# Hugging Face Space(Docker)용 이미지: API와 웹을 컨테이너 하나에 담는다.
# 로컬·CI는 Dockerfile.api, Dockerfile.web, docker-compose.yml을 그대로 쓴다.
# Space 저장소에는 scripts/build_space.sh가 이 파일을 루트의 Dockerfile로 옮겨 올린다.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /bin/uv

# Space 빌더는 BuildKit 캐시 마운트를 보장하지 않으므로 uv 캐시를 끄고 레이어에 남기지 않는다
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    PYTHONUNBUFFERED=1

# Space는 uid 1000으로 실행한다
RUN useradd --create-home --uid 1000 user

WORKDIR /app

# 서빙 의존성(onnxruntime 등) + 웹 그룹(streamlit, requests). PyTorch는 없다.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --group web --no-install-project

COPY README.md ./
COPY src ./src
RUN uv sync --frozen --no-default-groups --group web

COPY .streamlit ./.streamlit
COPY web ./web
COPY space/fetch_model.py space/start.sh ./space/
COPY models/class_mapping.json ./models/class_mapping.json

# 모델은 시작할 때 비공개 모델 저장소에서 받아 models/에 쓴다. 폴더 하나만 소유자를 바꾼다.
RUN chown user /app/models

USER user

ENV PATH="/app/.venv/bin:$PATH" \
    MODEL_PATH=/app/models/model.onnx \
    CLASS_MAPPING_PATH=/app/models/class_mapping.json \
    API_URL=http://127.0.0.1:8000

EXPOSE 7860
CMD ["sh", "space/start.sh"]
