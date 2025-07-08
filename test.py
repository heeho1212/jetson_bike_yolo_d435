import pyrealsense2 as rs
import numpy as np
import cv2
import time

# ✅ YOLOv4 설정
yolo_cfg = "darknet/cfg/yolov4.cfg"
yolo_weights = "darknet/yolov4.weights"
yolo_data = "darknet/cfg/coco.data"

# YOLO 모델 로드
net = cv2.dnn.readNetFromDarknet(yolo_cfg, yolo_weights)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)

# COCO 데이터셋 클래스 로드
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

# ✅ 거리 계산 함수
def get_distance(depth_frame):
    depth_image = np.asanyarray(depth_frame.get_data())
    depth_in_meters = depth_image * 0.001  # mm → meters
    h, w = depth_in_meters.shape
    center_x, center_y = w // 2, h // 2
    roi = depth_in_meters[center_y-1:center_y+2, center_x-1:center_x+2]
    valid_pixels = roi[roi > 0]  # 0이 아닌 값만 선택
    if valid_pixels.size > 0:
        return np.mean(valid_pixels)  # 유효한 거리값 평균 반환
    else:
        return 0.0  # 여전히 0이라면 측정 불가

# ✅ YOLOv4 객체 탐지 함수 (속도 최적화)
def detect_objects(frame):
    height, width = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (320, 320), swapRB=True, crop=False)  # 속도 개선 (416 → 320)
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

# ✅ 사람 인식 함수
def human():
    print("HiHiHiHiHiHiHiHiHiHiHiHiHiHiHiHi")

# ✅ 사람 아닌 객체 인식 함수안
def not_human():
    print("Nono")

# ✅ 메인 루프 (실시간 실행)
last_detected_time = 0
detect_interval = 1  # YOLO를 1초마다 실행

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

        # ✅ 일정 거리 이하인 경우에만 YOLO 실행
        current_time = time.time()
        if distance < 1.0 and current_time - last_detected_time > detect_interval:
            detections = detect_objects(color_image)

            for (box, conf, class_id) in detections:
                x, y, w, h = box
                label = str(classes[class_id])

                if class_id == 0:  # 사람 (COCO 데이터셋 기준)
                    cv2.rectangle(color_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(color_image, f"Person ({conf:.2f})", (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    human()
                else:
                    cv2.rectangle(color_image, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    cv2.putText(color_image, f"{label} ({conf:.2f})", (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    not_human()

            last_detected_time = current_time  # 마지막 실행 시간 갱신

        # ✅ 화면에 영상 출력
        cv2.imshow("RealSense Camera", color_image)

        # ✅ ESC 키(27번 키)를 누르면 종료
        key = cv2.waitKey(1)
        if key == 27:
            break

except KeyboardInterrupt:
    pass

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
