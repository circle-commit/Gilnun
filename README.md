# 길눈 (Gilnun)

**시각장애인을 위한 카메라 기반 보행 보조 어시스턴트**

'길눈이 밝다'의 길눈처럼, 길을 잘 찾는 눈이 되어 주는 앱입니다. (이전 이름: KOJINGAPLA)

스마트폰 카메라 영상을 실시간으로 분석하여 두 가지 방식으로 음성 안내를 제공하는 프로토타입입니다.

- **문자 읽기(OCR) 모드** — 표지판, 라벨, 문서, 메뉴 등 화면 속 글자를 읽어 음성으로 안내
- **실시간 보행 안내(Live) 모드** — 전방의 장애물·차량·사람 등을 탐지하고 위치(왼쪽/정면/오른쪽)와 위험도를 분석해 음성으로 안내

**iOS 앱은 서버 없이 기기 안에서 모든 분석을 수행합니다.** YOLO11m(Core ML)으로 물체 28종을 탐지하고 Apple Vision으로 한국어 문자를 인식하므로, 네트워크가 없어도 동작하고 카메라 영상이 기기 밖으로 나가지 않습니다. Android 앱도 같은 YOLO11m 모델(ONNX Runtime)과 ML Kit 한국어 문자 인식으로 기기 안에서 동작합니다. FastAPI 백엔드는 PaddleOCR(문자 인식)과 YOLOv8n(객체 탐지)으로 같은 안내를 만드는 기준 구현이며, 두 앱의 안내 로직은 테스트로 백엔드와 결과를 맞춥니다.

---

## 시스템 구성

```
iOS (온디바이스)
┌──────────────────────────────────────────────────────────┐
│ 카메라 ─► Live: YOLO11m (Core ML, 초당 약 5회) ─► 위치·위험도 분석 ─► 음성/햅틱 │
│        └► Text: Apple Vision 한국어 OCR ───────────────────► 음성/햅틱 │
└──────────────────────────────────────────────────────────┘

Android (온디바이스)
┌──────────────────────────────────────────────────────────┐
│ 카메라 ─► Live: YOLO11m (ONNX Runtime, 최대 초당 5회) ─► 위치·위험도 분석 ─► 음성/진동 │
│        └► Text: ML Kit 한국어 OCR ──────────────────────► 음성/진동 │
└──────────────────────────────────────────────────────────┘

백엔드 (기준 구현)
┌─────────────────────┐
│   FastAPI 백엔드       │
│   POST /analyze      │
│  mode=text → PaddleOCR │
│  mode=live → YOLOv8n   │
│  위치·위험도 분석·문장 생성 │
└─────────────────────┘
```

백엔드는 같은 `/analyze` 엔드포인트가 `mode` 파라미터(`text` / `live`)로 두 모드를 모두 처리합니다. iOS·Android 앱의 위험도·거리·안내 문장 로직은 백엔드 Python 코드를 Swift·Kotlin으로 옮긴 것이며, 테스트로 구현들의 결과가 같은지 확인합니다.

---

## 프로젝트 구조

```text
Gilnun/
├── backend/                    # FastAPI 백엔드
│   ├── main.py                 # API 진입점 (/analyze, /health, /health/ocr)
│   ├── ocr_runtime.py          # OCR 실행 환경 설정
│   ├── core/                   # 탐지/OCR 엔진 코어
│   ├── services/               # 비즈니스 로직
│   │   ├── guide_service.py            # live 모드 진입점
│   │   ├── safety_service.py           # 객체 탐지 + 안내 조합
│   │   ├── vision_service.py           # YOLO 추론, 한글 라벨 매핑
│   │   ├── guidance_message_service.py # 위험도 점수·음성 문장 생성
│   │   └── text_service.py             # PaddleOCR 문자 인식
│   └── tests/                  # pytest 테스트
├── frontend/
│   ├── IOS_Swift/Gilnun/       # SwiftUI iOS 앱 (온디바이스 Core ML 모델 포함)
│   ├── IOS_Swift/Tests/        # iOS 로직·모델 검증 테스트 (run_tests.sh)
│   └── Android/                # Kotlin(CameraX) Android 앱
├── vision/                     # YOLO 학습/검증/추론 스크립트
│   ├── train.py                # 모델 학습
│   ├── validate.py             # 모델 검증
│   ├── predict.py              # 추론 CLI + 백엔드용 Detector
│   ├── export_coreml.py        # iOS용 Core ML 변환
│   └── tracker_logic.py        # 접근(approach) 추적 로직
├── scripts/
│   └── convert_cvat_to_yolo.py # CVAT 어노테이션 → YOLO 포맷 변환
├── datasets/
│   ├── 15.인도보행영상/바운딩박스/  # 원본 입력 이미지 + CVAT 어노테이션 (Bbox_0001/ ...)
│   └── yolo_sidewalk/          # 변환된 YOLO 데이터셋 (data.yaml, images/train·val·test, 28개 클래스)
├── runs/                       # 학습/검증/예측 결과물
├── docs/                       # 비전 파이프라인·데모 문서
├── test_images/                # 추론 테스트용 입력 샘플 이미지 (Bbox_*.jpg)
├── requirements.txt            # Python 의존성
└── yolov8n.pt                  # YOLOv8n 사전학습 가중치
```

---

## 백엔드 실행

```bash
cd backend
source venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000
```

`backend/venv` 대신 새 Python 환경(Ubuntu 22.04 / Python 3.10 권장)을 만든다면 의존성을 먼저 설치하세요.

```bash
# CPU 전용 PyTorch 먼저 설치
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 나머지 의존성 설치
python -m pip install -r ../requirements.txt
```

주요 의존성: `ultralytics`(YOLOv8), `paddleocr` / `paddlepaddle`(OCR), `fastapi`, `uvicorn`, `opencv-python-headless`.

### API 엔드포인트

| 메서드 | 경로 | 설명 |
| --- | --- | --- |
| `GET` | `/health` | 서버 상태 확인 |
| `GET` | `/health/ocr` | OCR 모델 사용 가능 여부 확인 |
| `POST` | `/analyze` | 이미지 분석. form-data: `image`(파일), `mode`(`live` 또는 `text`) |

`/analyze` 응답 예시(live 모드)에는 `voice_guide`(음성 안내 문장), `warnings`, `risk_level`, `detections`(탐지된 객체 목록) 등이 포함됩니다.

---

## 프론트엔드

### iOS (`frontend/IOS_Swift`)
SwiftUI로 만든 `길눈` 앱. 서버 없이 기기에서 동작합니다. Xcode에서 `Gilnun.xcodeproj`를 열고 실제 기기에서 실행합니다(시뮬레이터에는 카메라가 없습니다).

- **실시간 보행 안내**: `ObjectDetector`가 번들된 `SidewalkDetector.mlpackage`(YOLO11m, 28종, 입력 640×384)를 초당 약 5회 실행하고, `SceneAnalyzer`가 접근 추적·위험도·거리 추정·안내 문장 생성을 수행합니다(`ApproachTracker`, `GuidanceEngine`).
- **LiDAR 실제 거리 (iPhone 12 Pro 이후 Pro 모델)**: LiDAR 카메라가 영상과 함께 주는 깊이 지도에서 물체 상자 안쪽의 거리를 재서(`DepthMap`), 5m 안의 물체는 "약 2미터 거리예요"처럼 미터로 알려 주고 거리 단계도 실제 거리로 정합니다. 안내한 뒤 1m 이상 가까워지면(3m 안) 다시 알려 줍니다. LiDAR가 없는 iPhone이나 5m보다 먼 물체는 상자 크기와 위치로 추정합니다.
- **가까운 장애물 경고 (LiDAR)**: 모델이 무엇인지 몰라도, 걸어가는 길(폭 약 70cm) 1.5m 안에 있는 단단한 물체를 깊이와 중력 방향으로 찾아 "바로 앞에 장애물이 있어요"처럼 알립니다(`CloseObstacleDetector`). 바닥과 낮은 턱은 빼고 발목부터 머리 높이까지 보므로, 흰 지팡이가 놓치는 튀어나온 간판이나 나뭇가지는 "머리 높이에 장애물"로 알립니다. 모델이 같은 물체를 "앞에" 있다고 이미 이름으로 안내했고 그 뒤로 0.5m 넘게 가까워지지 않았다면 겹쳐 말하지 않습니다. 이름으로 된 안내가 이 경고를 처음 대신할 때는 경고와 같은 우선순위로 말하고, 1m 안이면 "멈춰 주세요."로 시작합니다. 안내한 물체가 비켜나고 그 뒤의 다른 장애물이 드러나면 새 장애물로 다시 알립니다. 확신이 낮거나 아직 확인되지 않아 말하지 않은 탐지, 옆쪽으로 안내한 물체는 이 경고를 막지 않습니다.
- **문자 읽기**: `OCRFrameAnalyzer`가 Apple Vision으로 한국어·영어 문자를 인식하고, 화면이 안정되면 인식한 문장을 읽어 줍니다.
- 그 밖에 중복 음성 억제, 음성 출력(`SpeechManager` — 더 위급한 안내만 말을 끊고 끼어듦), 햅틱 피드백(`HapticFeedbackManager`)을 포함합니다. 말을 기다리는 안내는 가장 급한 것 하나만 남기고, 1m 안 장애물의 "멈춰 주세요"는 다른 위급 안내도 끊습니다. 방금 안내한 물체가 걷는 선에서 다가오기 시작했다는 안내도 같은 위급도의 앞 문장을 끊고 바로 나옵니다(차는 처음부터 가장 위급한 등급이라, 그러지 않으면 첫 문장이 끝날 때까지 기다립니다). 기다리다 버려지거나 중간에 끊겨 들리지 않은 안내(점자블록 안내 포함)는 추적기 기록을 되돌려(`GuidanceSpeechQueue`, `SceneAnalyzer.forget`), 상황이 그대로면 쿨다운이 지난 뒤 다시 안내합니다.
- **카메라 상태 알림**: 카메라 권한이 없으면 이유를 말하고 설정으로 가는 버튼을 보여 줍니다(기기 관리로 제한된 경우는 버튼 없이 이유만). 카메라가 멈추면(발열, 화면 분할, 다른 앱의 카메라 사용 등) 바로 음성과 진동으로 알리고, 멈춰 있는 동안 15초마다 다시 알리며, 다시 켜지면 알려 줍니다(`FrameWatchdog`). 이 알림은 더 위급한 경고를 끊지 않고 그 뒤에 나오며, 멈추기 전에 찍힌 프레임의 안내는 버립니다. 런타임 오류로 멈춘 카메라는 5초 간격으로 다시 켜 봅니다. 침묵이 "길이 비었다"로 들리지 않게 하기 위해서입니다.
- 무음 모드에서도 안내 음성이 나오고(다른 앱의 음악은 안내하는 동안만 작아지고, 팟캐스트는 잠시 멈춤), 앱을 쓰는 동안에는 화면이 자동으로 잠기지 않습니다.
- **화면**: 안내 카드 하나에 집중하고, 위험할수록 카드와 화면 테두리가 강조됩니다(색·아이콘·문구로 함께 구분). 시스템 글자 크기(Dynamic Type)를 따르고, iOS 26 이상에서는 리퀴드 글래스, 그 아래 버전에서는 반투명 재질을 씁니다. 상태별 화면은 `ContentView.swift`의 Xcode 미리보기에서 바로 볼 수 있습니다.
- **모드 전환**: 아래 버튼 외에도 화면 아무 곳이나 두 번 누르면(VoiceOver 사용 중에는 두 손가락으로 두 번 탭) 실시간 안내와 문자 읽기가 바뀝니다. 바뀔 때마다 진동과 음성으로 알려 주고, 처음 세 번은 전환 방법도 함께 안내합니다.
- **음성**: 기기에 내려받은 고품질 한국어 음성(향상된 품질·프리미엄)을 자동으로 쓰고, VoiceOver를 켠 사용자는 VoiceOver에서 정한 음성과 속도로 안내를 듣습니다. 고품질 음성은 설정 > 손쉬운 사용 > 읽기 및 말하기 > 음성 > 한국어에서 내려받습니다.

학습한 모델을 다시 변환하려면 macOS에서 다음을 실행합니다(`ultralytics`, `coremltools` 필요).

```bash
python -m vision.export_coreml
```

iOS 로직이 백엔드와 같은 결과를 내는지, Core ML 모델이 PyTorch 모델과 같은 객체를 찾는지 macOS에서 확인할 수 있습니다(Xcode 명령줄 도구와 `python3`만 필요).

```bash
frontend/IOS_Swift/Tests/run_tests.sh
```

이 테스트와 iOS 시뮬레이터 빌드는 PR마다 GitHub Actions(`.github/workflows/ios.yml`)에서도 자동으로 실행됩니다. `backend/services/guidance_message_service.py` 등 안내 로직을 바꿀 때는 Swift 코드도 함께 고치고 이 테스트를 실행하세요. 모델을 다시 학습했다면 `python frontend/IOS_Swift/Tests/make_detector_golden.py`로 기준 탐지 결과도 갱신합니다.

### Android (`frontend/Android`)
iOS 앱의 네이티브 Android 버전(`길눈`)입니다. iOS처럼 서버 없이 기기에서 동작하고, 인터넷 권한이 없어 카메라 영상이 기기 밖으로 나가지 않습니다. Android Studio에서 `frontend/Android`를 열고 Android 8.0 이상 실제 기기에서 실행합니다.

- **실시간 보행 안내**: iOS와 같은 YOLO11m 모델(`app/src/main/assets/sidewalk_detector.onnx`, 입력 640×384)을 ONNX Runtime으로 최대 초당 5회 실행하고, iOS에서 옮긴 `SceneAnalyzer`·`GuidanceEngine`·`ApproachTracker`가 접근 추적·위험도·안내 문장을 만듭니다. LiDAR가 없으므로 거리는 상자 크기와 위치로 추정합니다.
- **문자 읽기**: ML Kit 한국어 인식(기기 내)으로 글자를 찾고, 글자가 잘리면 휴대폰을 어느 쪽으로 옮길지 말해 줍니다. 화면이 안정되면 글자 부분을 확대해 다시 읽고, 숫자가 있는 줄은 두 번 똑같이 읽혔을 때만 읽어 줍니다. 어두우면 플래시를 켜고, 화면을 한 번 누르면 다시 읽습니다.
- **모드 전환·음성·진동**: 아래 버튼이나 화면 두 번 누르기로 모드를 바꾸고, 위급한 안내만 말을 끊으며, 다른 앱 소리는 안내하는 동안 작아집니다.

Android 안내 로직이 백엔드와 같은 결과를 내는지, ONNX 모델이 PyTorch 모델과 같은 객체를 찾는지 Android SDK 없이 확인할 수 있습니다(JDK 17 이상, Gradle, `python3` 필요). 모델을 다시 학습했다면 `python frontend/Android/tools/export_onnx.py`로 Android 모델도 다시 변환합니다.

```bash
frontend/Android/tests/run_tests.sh
```

---

## 비전 파이프라인

인도 보행 환경에 맞춘 28개 클래스를 탐지합니다: `person, car, truck, bus, bicycle, motorcycle, scooter, wheelchair, stroller, traffic_light, traffic_sign, pole, bollard, bench, tree_trunk, movable_signage, potted_plant, parking_meter, stop(버스 정류장), table, barricade, chair, fire_hydrant, kiosk, carrier, dog, traffic_light_controller, power_controller`.

iOS 앱의 모델은 YOLO11m으로, AI Hub 인도보행영상 전체(약 27만 장)로 학습했습니다. 라벨에서 빠진 물체(먼 기둥, 화면 가장자리의 차 등 약 2만 6천 개)는 이전 모델(YOLO11s)이 찾은 것으로 채웠습니다. 처음 모델(YOLOv8n, 20종, 약 6만 7천 장)과 학습에 쓰지 않은 녹화(test 세트)에서 앱과 같은 조건(9:16 세로 화면, 화면의 1% 이상인 물체, 신뢰도 0.25)으로 비교한 결과입니다. 세로 화면에 절반 넘게 잘린 물체는 점수에서 뺍니다.

| 클래스 | YOLOv8n 재현율 | YOLO11s 재현율 | YOLO11m 재현율 | YOLO11m 정밀도 (YOLO11s) |
|---|---|---|---|---|
| 기존 20종 전체 | 0.852 | 0.908 | **0.929** | 0.805 (0.817) |
| 새 8종 전체 (바리케이드, 의자, 소화전 등) | — | 0.772 | **0.823** | 0.753 (0.742) |
| 전동 킥보드 | 0.000 | 0.800 | **0.900** | 0.750 (0.727) |
| 휠체어 | 0.000 | 0.978 | 0.978 | 0.967 (0.946) |
| 유모차 | 0.068 | 0.951 | **0.975** | 0.913 (0.945) |
| 사람 | 0.890 | 0.941 | **0.952** | 0.934 (0.926) |

`python -m vision.analyze_errors`로 오류를 나눠 보면, 남은 오탐의 상당수는 데이터에 라벨이 빠진 실제 물체(특히 사람, 기둥, 나무)라서 실제 정밀도는 이보다 높습니다. 무작위로 뽑은 오탐 48개 중 약 86%(YOLO11s는 약 92%)가 그런 물체였습니다. 놓치는 물체는 화면의 1~3%인 작은(먼) 물체(재현율 0.90, YOLO11s 0.87)와 화면을 40% 넘게 채우는 아주 가까운 물체(0.86)에 몰려 있고, 아주 가까운 물체는 LiDAR가 종류와 관계없이 경고합니다. 아이폰 16 Pro에서 한 장 처리에 약 6ms(YOLO11s 약 2ms)가 걸립니다.

다시 학습하는 절차(데이터 받기, GPU 서버 학습, 앱 반영)는 [`docs/retraining.md`](docs/retraining.md)에 정리되어 있습니다. 백엔드는 아직 처음 모델(YOLOv8n)을 씁니다.

```bash
# 학습 (기본값: YOLO11m, 40 에폭, 배치 128, 사용 가능한 GPU 자동 선택)
python scripts/build_balanced_train_list.py   # 드문 클래스 보강 → data_balanced.yaml
python scripts/pseudo_label.py                # 라벨에서 빠진 물체 채우기 → datasets/yolo_sidewalk_pl
python -m vision.train --data datasets/yolo_sidewalk_pl/data_balanced.yaml

# 검증 (Ultralytics mAP)
python -m vision.validate --weights runs/sidewalk/yolo11m_sidewalk/weights/best.pt

# 앱 기준 평가: 9:16 세로 화면, 화면의 1% 이상인 물체, 신뢰도 0.25에서 클래스별 정밀도·재현율
python -m vision.evaluate_app --weights runs/sidewalk/yolo11m_sidewalk/weights/best.pt

# 추론 (이미지 / 웹캠 + 접근 추적)
# 입력 이미지는 test_images/ 폴더의 샘플(Bbox_*.jpg)을 사용하거나 직접 지정합니다.
python -m vision.predict --weights .../best.pt --source test_images/Bbox_0099_MP_SEL_011528.jpg
python -m vision.predict --weights .../best.pt --source test_images/   # 폴더 전체
python -m vision.predict --weights .../best.pt --source 0 --track-approach
```

CPU 추론은 `yolov8n`, `device="cpu"`, `imgsz=416`, `conf=0.35`, `iou=0.5`, `max_det=20` 설정을 사용합니다. 자세한 내용은 [`docs/vision_pipeline.md`](docs/vision_pipeline.md)를 참고하세요.

### 안내 문장 생성 방식
백엔드는 단순 탐지에 그치지 않고 다음을 수행합니다.

- **위치 분석**: 바운딩 박스 중심을 기준으로 왼쪽/정면/오른쪽 구분
- **위험도 점수화**: 객체 종류, 위치, 화면 점유 면적, 수직 위치, 신뢰도, 접근 여부로 0~100 점수 산출 → `low/medium/high/critical` 등급화
- **거리 추정**: 객체 그룹별 임계값으로 `far/near/close/very_close` 단계 추정 (iOS 앱은 LiDAR가 있으면 실제 거리로 1.2m·2.5m·5m 기준 적용)
- **접근 추적**: 프레임마다 박스를 이전 프레임의 박스와 일대일로 이어 물체마다 추적 ID를 붙이고(움직이던 방향으로 예측한 위치도 함께 비교, 잠깐 가려졌다 같은 자리에 다시 나타나면 12초까지 같은 ID), 같은 추적의 박스 크기 증가율로 다가오는 물체를 감지합니다. 화면 가장자리에 걸린 박스는 넓이와 함께 높이(위아래 가장자리면 너비)도 커져야 다가온다고 판단해, 옆에서 화면으로 들어오거나 걸어가는 사용자 옆으로 빠져나가는 물체, 흔들리는 가는 기둥을 다가온다고 하지 않습니다. iOS 앱은 휴대폰 움직임으로 걸음을 세어(권한 요청 없음) 걷는 속도를 추정하고, 박스 아래쪽이 땅에 닿는 위치로 거리를 어림해 사용자 자신의 걸음만큼 커지는 것은 빼고 판단합니다. 그래서 걸어가며 지나치는 주차 차량이나 세워진 킥보드를 '다가온다'고 하지 않고, 스스로 다가오는 물체와 걷는 선(좌우 0.5m) 안에 서 있는 물체만 '다가옴'으로 봅니다. 서 있을 때나 걸음을 알 수 없을 때는 예전처럼 박스 증가율만 봅니다. 휴대폰이 걷는 방향에서 돌아가 있으면 자이로 회전과 정지 물체들이 퍼져 나가는 중심점으로 실제 걷는 방향을 찾아 그 선을 기준으로 삼습니다. 옆에서 천천히 걷는 선으로 다가오는 사람·자전거나 후진해 길을 가로지르는 차는, 최근 2초 동안 박스가 걷는 선 쪽으로 옮겨 가는 추세로 미리 알아채 걷는 선 안의 물체처럼 바로 경고하고, 재생 중인 다른 안내를 끊고 들어갑니다(자이로 방향이 없으면 이 판단은 하지 않습니다).
- **음성 중복 억제**: 안내 상태를 추적 ID별로 기억해 같은 물체의 반복 안내를 쿨다운으로 억제하고, 같은 종류·같은 쪽의 안내도 일정 시간 묶습니다(길옆에 줄지어 선 차를 한 대씩 말하지 않음). 변화는 직전 프레임이 아니라 마지막으로 말했을 때와 비교하므로, 쿨다운 중에 생긴 '다가옴'·'정면 진입'은 사라지지 않고 쿨다운이 끝나면 안내합니다. 걷는 선 안에서 처음 다가오는 사람·차·자전거 등은 다른 물체의 쿨다운에 막히지 않고, 같은 물체를 방금 안내했어도 더 위급해지면 바로 이어서 말합니다. 가중치 기반 템플릿으로 자연스러운 한국어 안내 문장을 만듭니다.

---

## 데이터셋 준비

CVAT로 어노테이션한 데이터를 YOLO 포맷으로 변환할 수 있습니다.

```bash
python scripts/convert_cvat_to_yolo.py
```

- **입력 이미지 위치**: `datasets/15.인도보행영상/바운딩박스/` — `Bbox_0001/`, `Bbox_0002/` … 폴더 아래에 원본 이미지와 CVAT 어노테이션이 함께 들어 있습니다. `scripts/download_aihub.py`로 AI Hub에서 받습니다.
- **출력 위치**: `datasets/yolo_sidewalk/images/{train,val,test}` 및 `datasets/yolo_sidewalk/labels/{train,val,test}` — 줄인 JPEG 이미지와 YOLO 라벨(28종)이 저장됩니다. test는 학습에서 통째로 뺀 녹화 묶음입니다.

데이터 받기부터 GPU 서버 학습, 앱 반영까지의 전체 순서는 [docs/retraining.md](docs/retraining.md)에 있습니다.

데이터셋 설정은 [`datasets/yolo_sidewalk/data.yaml`](datasets/yolo_sidewalk/data.yaml)에 정의되어 있습니다.

> `datasets/`는 용량 문제로 `.gitignore`에 등록되어 있어, 저장소에는 구조 확인용 **샘플 파일만** 포함되어 있습니다 — CVAT 입력 예시(`Bbox_0001/MP_SEL_000001.jpg` + `0617_01.xml`), 변환된 YOLO 이미지·라벨 쌍 일부, `data.yaml`. 전체 데이터셋은 AI Hub **인도보행영상**에서 받아 위 변환 스크립트로 생성합니다.

### 학습 데이터 예시

데이터셋은 AI Hub **인도보행영상** 공개 데이터셋을 YOLO 포맷으로 변환한 것입니다. 지금 모델은 녹화 2,480개 전체로 만든 **train 269,324장 / val 67,390장 / test 13,027장**, 28개 클래스로 학습했습니다. 처음 모델은 그중 `Bbox_0001`~`Bbox_0410`(train 66,538장 / val 16,715장), 20개 클래스로 학습했습니다. 분할은 고정 시드로 수행되며 `datasets/yolo_sidewalk/split_manifest.json`에 기록됩니다. 아래 예시 이미지는 처음 학습 때의 것입니다.

#### 1. 학습 배치 시각화 (Ground Truth 박스 포함)

모델이 실제로 학습하는 이미지에 정답 바운딩 박스를 그린 모자이크입니다. 모자이크 증강(mosaic augmentation)이 적용된 상태 그대로입니다.

| | | |
| --- | --- | --- |
| ![train_batch0](docs/images/dataset/train_batch0.jpg) | ![train_batch1](docs/images/dataset/train_batch1.jpg) | ![train_batch2](docs/images/dataset/train_batch2.jpg) |

학습 후반(마지막 에폭 구간, 모자이크 증강 비활성화 이후)의 배치입니다.

| | | |
| --- | --- | --- |
| ![train_batch291130](docs/images/dataset/train_batch291130.jpg) | ![train_batch291131](docs/images/dataset/train_batch291131.jpg) | ![train_batch291132](docs/images/dataset/train_batch291132.jpg) |

#### 2. 데이터셋 통계

전체 학습 데이터의 클래스 분포와 바운딩 박스 크기·위치 분포입니다.

![labels](docs/images/dataset/labels.jpg)

#### 3. 원본 이미지 + YOLO 라벨 쌍

학습 데이터는 이미지 1장당 라벨 텍스트 파일 1개로 구성됩니다. 라벨 형식은 `class_id x_center y_center width height`(0~1 정규화 좌표)입니다.

![raw_sample](docs/images/dataset/Bbox_0001_MP_SEL_000001.jpg)

`datasets/yolo_sidewalk/labels/train/Bbox_0001_MP_SEL_000001.txt`:

```text
14 0.678070 0.519764 0.030734 0.202676   # tree_trunk
15 0.580904 0.392657 0.033911 0.124796   # movable_signage
14 0.616492 0.390560 0.027745 0.266491   # tree_trunk
14 0.579716 0.382088 0.019630 0.150176   # tree_trunk
1 0.885651 0.369583 0.028698 0.031204    # car
10 0.973464 0.336532 0.017865 0.031213   # traffic_sign
1 0.959010 0.426852 0.075729 0.070370    # car
1 0.925755 0.628333 0.148490 0.331296    # car
1 0.913073 0.411991 0.063437 0.061204    # car
15 0.649911 0.391602 0.043427 0.222093   # movable_signage
```

다양한 촬영 구간(`Bbox_0100`, `Bbox_0200`, `Bbox_0300`)의 학습 이미지 예시입니다. 각 이미지에는 같은 이름의 YOLO 라벨 파일이 `datasets/yolo_sidewalk/labels/train/`에 함께 존재합니다.

| Bbox_0100 | Bbox_0200 | Bbox_0300 |
| --- | --- | --- |
| ![sample_0100](docs/images/dataset/Bbox_0100_MP_SEL_011651.jpg) | ![sample_0200](docs/images/dataset/Bbox_0200_MP_SEL_034653.jpg) | ![sample_0300](docs/images/dataset/Bbox_0300_MP_SEL_045651.jpg) |

#### 4. 정답(Ground Truth) vs 모델 예측 비교

검증 세트에서 정답 라벨과 학습된 모델의 예측 결과를 나란히 비교한 것입니다.

| Ground Truth | Prediction |
| --- | --- |
| ![val_labels](docs/images/dataset/val_batch0_labels.jpg) | ![val_pred](docs/images/dataset/val_batch0_pred.jpg) |

---

## 문서

- [`docs/vision_pipeline.md`](docs/vision_pipeline.md) — YOLOv8n 비전 파이프라인 상세
- [`docs/retraining.md`](docs/retraining.md) — GPU 서버에서 탐지 모델을 다시 학습하고 앱에 넣는 방법
- [`docs/demo_presentation_summary.md`](docs/demo_presentation_summary.md) — 데모 발표 자료 요약(시스템 아키텍처, 모드별 UX, 학습 결과)

---

## 향후 개선 방향

- 실제 아이폰 촬영 영상으로 탐지 성능 검증
- 걸음 보정과 걷는 방향 추정을 실제 기기에서 검증하기: Debug 빌드를 `-GilnunDebugTrace YES`로 실행해 기록하고 `frontend/IOS_Swift/Tools/TraceReplay/replay.sh`로 재생합니다. 절차는 [`docs/field_test_ko.md`](docs/field_test_ko.md)
- 옆에서 다가오는 물체 판정(가로지름)이 실제 기기에서 주차 차량을 잘못 잡지 않는지 현장 기록으로 확인하기(휴대폰을 10~15° 돌려 든 경우 포함)
- 휴대폰을 30° 가까이 돌려 들었을 때 가로지르는 사람이 걷는 방향 추정을 끌어당겨 옆에 서 있는 사람을 가로지른다고 잘못 보는 경우, 자이로 잡음으로 한두 프레임 잘못 켜지는 경우를 현장 기록으로 확인하기(합성에서 막는 방법은 진짜로 가로지르는 사람의 경고를 늦춰 보류)
- LiDAR 거리 변화로 다가오는 물체를 더 빨리 감지
- 문자 감지·위험 경고·방향 안내용 햅틱 피드백 확장
- Android 실제 기기에서 탐지 속도·문자 인식 신뢰도 기준 검증 및 다국어 OCR 개선
