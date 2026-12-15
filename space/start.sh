#!/bin/sh
# Hugging Face Space 시작 스크립트: 컨테이너 하나에서 API와 웹을 함께 띄운다.
# - API(FastAPI)는 컨테이너 안에서만 듣는다 (127.0.0.1:8000)
# - 웹(Streamlit)은 Space가 여는 포트(7860)로 듣고, API를 컨테이너 안에서 부른다
set -e

python space/fetch_model.py

uvicorn pill_serving.api:app --host 127.0.0.1 --port 8000 &

exec streamlit run web/streamlit_app.py --server.address=0.0.0.0 --server.port="${PORT:-7860}"
