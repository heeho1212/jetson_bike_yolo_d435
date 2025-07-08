import pyrealsense2 as rs
import numpy as np
import cv2
import time
import smbus2  # 추가된 부분(I2C 통신)

# ✅ YOLOv4 설정
yolo_cfg = "darknet/cfg/yolov4.cfg"
yolo_weights = "darknet/yolov4.weights"
yolo_data = "darknet/cfg/coco.data"

# YOLO 모델 로드
net = cv2.dnn.readNetFromDarknet(yolo_cfg, yolo_weights)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)

last_human_signal_time = 0
human_signal_interval = 2

# 클래스 이름 로드
with open("darknet/data/coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]

layer_names = net.getLayerNames()
output_layers = [layer_names[int(i) - 1] for i in net.getUnconnectedOutLayers().flatten()]

# ✅ RealSense 파이프라인 설정
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
pipeline.start(config)

# ✅ I2C 설정 (Jetson Nano → Arduino)
I2C_ADDR = 0x50  # Arduino의 I2C 주소
bus_number = 1   # Jetson Nano I2C 버스 번호
import smbus2
bus = smbus2.SMBus(bus_number)

# ✅ 거리 계산 함수
def get_distance(depth_frame):
    depth_image = np.asanyarray(depth_frame.get_data())
    depth_in_meters = depth_image * 0.001
    h, w = depth_in_meters.shape
    center_x, center_y = w // 2, h // 2
    roi = depth_in_meters[center_y-1:center_y+2, center_x-1:center_x+2]
    valid_pixels = roi[roi > 0]
    if valid_pixels.size > 0:
        return np.mean(valid_pixels)
    else:
        return 0.0

# ✅ YOLOv4 객체 탐지 함수 (속도 최적화)
def detect_objects(frame):
    height, width = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (320, 320), swapRB=True, crop=False)
    net.setInput(blob)

    layer_outputs = net.forward(output_layers)
    boxes, confidences, class_ids = [], [], []

    for output in layer_outputs:
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.5:
                box = detection[0:4] * np.array([width, height, width, height])
                (center_x, center_y, w, h) = box.astype("int")
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                boxes.append([x, y, int(w), int(h)])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.4, 0.5)

    results = []
    if indices is not None and len(indices) > 0:
        for i in indices.flatten():
            results.append((boxes[i], confidences[i], class_ids[i]))
    return results

# ✅ 사람 인식 시 Arduino에 신호 보내는 함수
def human():
    global last_human_signal_time
    current_time = time.time()

    # 마지막 전송에서 2초가 지났는지 확인
    if current_time - last_human_signal_time >= human_signal_interval:
        try:
            bus.write_byte(I2C_ADDR, 1)  # Arduino로 신호 전송
            print("✅ 사람 감지: Arduino에 I2C 신호 전송됨")
            last_human_signal_time = current_time  # 전송 시간 갱신
        except Exception as e:
            print(f"I2C 전송 오류: {e}")
    else:
        print("⚠️ 신호 전송 간격 유지 중 (아직 2초가 지나지 않음)")



# ✅ 사람 아닌 객체 인식 함수
def not_human():
    print("Nono")

# ✅ 메인 루프
last_detected_time = 0
detect_interval = 1

try:
    while True:
        frames = pipeline.wait_for_frames()
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()

        if not depth_frame or not color_frame:
            print("Error: Frame not received")
            continue

        # ✅ 거리 측정
        distance = get_distance(depth_frame)
        if distance == 0.0:
            print("Warning: No valid depth detected, skipping frame")
            continue

        print(f"Distance: {distance:.2f} meters")

        # ✅ 컬러 이미지 변환
        color_image = np.asanyarray(color_frame.get_data())

        # ✅ 거리 정보 화면에 표시
        cv2.putText(color_image, f"Distance: {distance:.2f}m", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

        # ✅ YOLO 객체 탐지 실행
        current_time = time.time()
        if distance < 1.0 and current_time - last_detected_time > detect_interval:
            detections = detect_objects(color_image)

            for (box, conf, class_id) in detections:
                x, y, w, h = box
                label = str(classes[class_id])

                if class_id == 0:  # 사람 클래스 ID는 0
                    cv2.rectangle(color_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(color_image, f"Person ({conf:.2f})", (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    human()
                else:
                    cv2.rectangle(color_image, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    cv2.putText(color_image, f"{label} ({conf:.2f})", (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    not_human()

            last_detected_time = current_time

        # ✅ 영상 화면 출력
        cv2.imshow("RealSense Camera", color_image)

        key = cv2.waitKey(1)
        if key == 27:
            break

except KeyboardInterrupt:
    pass

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
