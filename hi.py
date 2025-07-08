import pyrealsense2 as rs
import numpy as np
import cv2

# RealSense 파이프라인 설정
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)  # 컬러 스트림 활성화
pipeline.start(config)

# 거리 계산 함수
def get_distance(depth_frame):
    depth_image = np.asanyarray(depth_frame.get_data())
    depth_in_meters = depth_image * 0.001  # mm → meters

    # 중심부 3x3 영역 평균 거리 계산
    h, w = depth_in_meters.shape
    center_x, center_y = w // 2, h // 2
    roi = depth_in_meters[center_y-1:center_y+2, center_x-1:center_x+2]  # 3x3 영역
    valid_pixels = roi[roi > 0]  # 0이 아닌 값만 선택

    if valid_pixels.size > 0:
        return np.mean(valid_pixels)  # 유효한 거리값 평균 반환
    else:
        return 0.0  # 여전히 0이라면 측정 불가

# 메인 루프
try:
    while True:
        frames = pipeline.wait_for_frames()
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()

        if not depth_frame or not color_frame:
            print("Error: Frame not received")
            continue  # 다음 루프 진행

        # 거리 측정
        distance = get_distance(depth_frame)
        if distance == 0.0:
            print("Warning: No valid depth detected, skipping frame")
            continue

        print(f"Distance: {distance:.2f} meters")

        # 컬러 이미지 변환
        color_image = np.asanyarray(color_frame.get_data())

        # 거리 정보 화면에 표시
        cv2.putText(color_image, f"Distance: {distance:.2f}m", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

        # 화면에 영상 출력
        cv2.imshow("RealSense Camera", color_image)

        # ESC 키(27번 키)를 누르면 종료
        key = cv2.waitKey(1)
        if key == 27:
            break

except KeyboardInterrupt:
    pass

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
