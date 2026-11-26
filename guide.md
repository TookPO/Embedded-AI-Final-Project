# CLIP 추론 안내

## 구성

- `clip/`: OpenAI CLIP 모델, 가중치 로드, 전처리와 토크나이저.
- `pruning/`, `quant/`: 팀이 가지치기와 양자화를 작성할 빈 폴더.
- `experiment.ipynb`: 모델 선택, CIFAR-10 예시 로드와 추론 결과 표시.

`clip/`에는 원본의 `model.py`, `clip.py`, `simple_tokenizer.py`, `__init__.py`와 토크나이저 어휘 파일만 가져왔습니다.

## 로컬 가상환경과 실행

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

추론 셀의 `random_sample`을 `True`로 설정하면 실행할 때마다 무작위 샘플을 선택하고, `False`로 설정하면 첫 번째 샘플을 사용합니다.

## Colab에서 실행

Colab에서 **런타임 → 런타임 유형 변경 → GPU**를 선택합니다. `experiment.ipynb`를 Colab에서 열고 첫 셀을 실행하기 전에 아래를 별도 셀에서 실행합니다.

```python
!git clone https://github.com/seongyoun/Embedded-AI-Final-Project.git
%cd Embedded-AI-Final-Project
!git checkout feat/eval-baseline
!pip install -r requirements.txt
```

GitHub에서 노트북을 열더라도 로컬 `clip/`을 사용하려면 위의 clone과 디렉터리 이동이 필요합니다. 현재 프로젝트 파일이 원격 브랜치에 올라간 뒤 실행하거나 해당 파일을 Colab에 직접 업로드해야 합니다. Colab에 이미 설치된 패키지는 요구사항을 만족하면 재설치되지 않습니다.

이후 노트북 셀을 순서대로 실행합니다. Colab에서는 로컬 가상환경 생성, `ipykernel` 등록, `python -m notebook` 실행이 필요하지 않습니다.

## VS Code + Colab 확장에서 실행

VS Code에 **Jupyter**와 Google **Colab** 확장을 설치하고 저장소 폴더를 엽니다. `experiment.ipynb`에서 **Select Kernel → Colab → Auto Connect**를 선택하고 Google 로그인을 허용합니다. GPU가 필요하면 **New Colab Server**에서 GPU 머신을 선택합니다.

코드는 원격 Colab 서버에서 실행되므로 로컬 `clip/`이 서버에 없으면 `import clip`이 실패합니다. VS Code 탐색기에서 `clip/`과 `requirements.txt`를 선택해 우클릭하고 **Upload to Colab**으로 업로드합니다. Colab 패널의 **Contents**에서 `/content`에 업로드되었는지 확인합니다.

노트북의 첫 셀 전에 별도 셀에서 실행합니다.

```python
%cd /content
!ls
!pip install -r requirements.txt
```

`clip/`과 `requirements.txt`가 표시되는지 확인한 뒤 노트북 셀을 순서대로 실행합니다. 로컬 venv, ipykernel 등록, `python -m notebook`이나 git clone은 필요하지 않습니다.

서버가 제거되거나 초기화되면 업로드 파일과 `./data`의 CIFAR-10 데이터, 다운로드한 가중치가 사라집니다. 연결이 끊긴 뒤에도 파일이 남아 있는지 확인하고 필요하면 다시 업로드하세요. 로컬 `clip/` 수정 사항도 다시 업로드해야 서버에 반영됩니다.
