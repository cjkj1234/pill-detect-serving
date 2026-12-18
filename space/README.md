---
title: PillDetect
emoji: 💊
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: YOLO11 알약 탐지 모델 ONNX 서빙 데모
---

# PillDetect 알약 탐지 데모

알약 사진을 올리면 YOLO11 모델이 알약의 위치와 종류(56종 중)를 찾아 줍니다.
모델은 ONNX Runtime(CPU)으로 돌고, FastAPI가 추론을, Streamlit이 화면을 맡습니다.

- 코드: [github.com/cjkj1234/pill-detect-serving](https://github.com/cjkj1234/pill-detect-serving)
- 학습: [github.com/cjkj1234/beginner-project-pill](https://github.com/cjkj1234/beginner-project-pill)

> 연구·학습용 데모입니다. 실험실에서 촬영한 알약 사진으로 학습해서 일반 사진에서는 정확도가 낮습니다.
> 복약 판단이나 약 식별 같은 의료 목적으로 사용하지 마세요.
