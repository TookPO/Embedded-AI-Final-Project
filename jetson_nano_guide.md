# Jetson Nano CLIP inference test (not Model Compression!)

## 준비

프로젝트 폴더를 Nano에 복사하고 터미널에서 해당 폴더로 이동합니다. `clip/`, `inference_test.py`, `inference_images/`가 필요합니다.

Nano의 JetPack과 Python에 맞는 PyTorch 및 torchvision을 설치하고, `numpy`, `pillow`, `ftfy`, `regex`, `tqdm`, `packaging`도 설치합니다. 기존 CLIP 로더는 PyTorch 1.7.1 이상을 권장합니다. Nano에 Python 3.6이 설치된 경우 현재 패키지의 최신 버전이나 `requirements.txt` 전체가 호환된다고 보장할 수 없습니다. JetPack에 맞는 NVIDIA PyTorch와 호환 torchvision 및 각 패키지 버전을 별도로 확인하세요. 이 환경의 호환성은 아직 검증하지 않았습니다.

## 실행

프로젝트 루트에서 실행합니다. 기본 장치는 `cuda`이며, CUDA를 사용할 수 없으면 오류가 발생합니다.

```bash
python3 inference_test.py --image inference_images/cat_00434.png
python3 inference_test.py --image inference_images/
```

CPU로 실행하려면 `--device cpu`를 명시합니다. 기본 모델은 `ViT-B/32`이며 원본 CLIP의 모델 이름 또는 `clip.load`가 지원하는 체크포인트 경로를 지정할 수 있습니다.

```bash
python3 inference_test.py --device cpu --model ViT-B/32 --image inference_images/cat_00434.png
```

원본 사전학습 모델은 처음 실행할 때 인터넷 연결로 다운로드되며 기본적으로 `~/.cache/clip`에 저장됩니다. 이미지는 한 장씩 처리하며, 출력의 점수는 CIFAR-10 클래스 프롬프트 간 상대적인 softmax 점수입니다. 파일명의 `클래스_숫자` 형식에서 추정한 정답이 없으면 `unknown`으로 표시됩니다.

## 로그 저장

```bash
set -o pipefail
python3 -u inference_test.py --image inference_images/ 2>&1 | tee inference.log
```

로그에는 작업 디렉터리, 재구성한 Python 실행 명령, 요청한 모델, 로드에 성공한 모델 파일의 절대 경로와 사용한 장치가 기록됩니다. 모델 이름을 지정한 경우 원본 CLIP의 캐시 파일 경로이고, 체크포인트를 지정한 경우 해당 파일 경로입니다. 셸 환경과 리디렉션은 기록되지 않으며, Python 3.6에서는 인터프리터 옵션도 재구성되지 않습니다. 정확한 재실행을 위해 필요한 환경 설정은 따로 기록하세요.

실제 Jetson Nano에서의 실행은 아직 검증하지 않았습니다.

