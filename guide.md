# CLIP 추론 안내

## 구성

- `clip/`: OpenAI CLIP 모델, 가중치 로드, 전처리와 토크나이저.
- `pruning/`, `quant/`: 팀이 가지치기와 양자화를 작성할 빈 폴더.
- `experiment.ipynb`: 모델 선택, CIFAR-10 예시 로드와 추론 결과 표시.

`clip/`에는 원본의 `model.py`, `clip.py`, `simple_tokenizer.py`, `__init__.py`와 토크나이저 어휘 파일만 가져왔습니다. 원본의 학습·테스트 코드, 노트북, 패키징 및 데이터 스크립트 등은 포함하지 않았습니다. `clip/LICENSE`는 MIT 라이선스 고지 의무로 유지합니다.

## 가상환경과 실행

저장소 루트에서 가상환경을 만들고 패키지를 설치합니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name clip-project --display-name "Python (clip-project)"
python -m notebook
```

Windows에서는 활성화 명령으로 `.venv\Scripts\activate`를 사용합니다. Jupyter에서 `experiment.ipynb`를 열고 **Python (clip-project)** 커널을 선택해 셀을 순서대로 실행합니다.

노트북의 `model_name`을 `clip.available_models()`에 표시된 이름으로 바꾸어 모델 크기를 선택합니다. 가중치와 CIFAR-10은 처음 실행할 때 다운로드됩니다. Jetson 환경의 패키지 호환성은 확인되지 않았습니다.
