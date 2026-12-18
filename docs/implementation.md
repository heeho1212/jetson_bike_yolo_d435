# 인식 파이프라인과 버전 차이

2025년 7월에 올린 [v2.py](../v2.py)를 기준으로 소스에서 확인되는 동작을 정리했다.

1. pyrealsense2로 640 × 480 깊이 영상과 컬러 영상을 각각 30 FPS로 요청한다. 이는 추론 주파수와 다르다.
2. NumPy로 중앙 3 × 3 영역에서 0을 제외한 평균 깊이를 구한다. 코드에서는 깊이 단위에 0.001을 곱한다.
3. 거리가 1.0 m 미만이고 직전 탐지 후 1초가 지났을 때 OpenCV DNN의 CUDA 백엔드에서 YOLOv4를 실행한다.
4. 사람 클래스가 검출되면 smbus2를 통해 Arduino에 한 바이트를 보낸다. 신호 전송 간격은 최소 2초다.

| 자료 | 인식 조건과 모델 |
|---|---|
| 연구 발표 소프트웨어 설계 | 1.5 m 이내, YOLOv4 |
| 시범 주행 결과 서술 | YOLOv4-Tiny |
| 공개 소스 | 1.0 m 미만, yolov4.cfg와 yolov4.weights |

주행 당시 실행한 파일과 모델 체크섬이 없어 세 설정을 하나로 단정할 수 없다.

## 실행 전 확인

- [hi.py](../hi.py)는 거리 측정, [test.py](../test.py)는 인식 시 출력, [df.py](../df.py)는 통신을 각각 확인하는 독립 실험이다. [servo_motor.py](../servo_motor.py)는 초기 GPIO 실험이다.
- 실행 위치를 기준으로 `darknet/cfg/yolov4.cfg`, `darknet/yolov4.weights`, `darknet/data/coco.names`가 필요하다. 루트의 기존 `coco.names`는 HTML이므로 클래스 목록으로 사용하지 않는다.
- 모델 가중치와 Arduino 수신 스케치는 포함되어 있지 않다. 전체 조향 동작의 재현에는 수신 코드와 실제 기구 사양이 필요하다.
