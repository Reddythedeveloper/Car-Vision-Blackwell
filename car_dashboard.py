import cv2
import numpy as np
from ultralytics import YOLO
import time

# --- 1. GEOMETRY SETUP (Bird's Eye View) ---
# Calibration for speed math: meters per pixel
# These points should be adjusted based on your specific video perspective
SOURCE = np.float32([[450, 400], [830, 400], [1100, 700], [180, 700]])
TARGET = np.float32([[0, 0], [400, 0], [400, 600], [0, 600]])
M = cv2.getPerspectiveTransform(SOURCE, TARGET)
SPEED_LIMIT = 60 # km/h

# --- 2. LOAD OPTIMIZED ENGINE ---
model = YOLO("yolo11n.engine", task="detect")
cap = cv2.VideoCapture("C:\\Users\\Uday\\Downloads\\traffic_video.mp4") # Use your video file here
fps = cap.get(cv2.CAP_PROP_FPS)

track_history = {}
car_count = 0
counted_ids = set()

# Get video properties to set up the recorder
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

# Set up Video Recorder
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter("C:\Users\Uday\Downloads\blackwell_demo.mp4", fourcc, fps, (w, h))

print(f"Recording started: {w}x{h} at {fps} FPS")


while cap.isOpened():
    success, frame = cap.read()
    if not success: break
    
    start_time = time.time()

    # 3. RUN TRACKER (Optimized Blackwell Inference)
    results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy().astype(int)

        for box, track_id in zip(boxes, ids):
            x1, y1, x2, y2 = box
            curr_pos = (int((x1 + x2) / 2), int(y2))

            if track_id not in counted_ids:
                car_count += 1
                counted_ids.add(track_id)

            color = (0, 255, 0) # Default Green
            if track_id in track_history:
                prev_pos = track_history[track_id]
                
                # Math: Transform points and calculate displacement
                p1 = cv2.perspectiveTransform(np.array([prev_pos], dtype='float32').reshape(-1,1,2), M)
                p2 = cv2.perspectiveTransform(np.array([curr_pos], dtype='float32').reshape(-1,1,2), M)
                dist = np.linalg.norm(p1 - p2) * 0.05 # 1px = 0.05 meters
                speed = dist * fps * 3.6 # km/h
                
                if speed > SPEED_LIMIT: color = (0, 0, 255) # Red for Alert
                
                cv2.putText(frame, f"{int(speed)} km/h", (int(x1), int(y1)-15), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            track_history[track_id] = curr_pos
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

    # --- 4. HUD (DASHBOARD) ---
    latency_ms = (time.time() - start_time) * 1000
    cv2.rectangle(frame, (20, 20), (320, 150), (0, 0, 0), -1) # HUD Background
    cv2.putText(frame, f"CARS COUNTED: {car_count}", (40, 60), 1, 1.5, (255, 255, 255), 2)
    cv2.putText(frame, f"GPU LATENCY: {latency_ms:.1f}ms", (40, 100), 1, 1.2, (0, 255, 0), 2)
    cv2.putText(frame, "RTX 5060 BLACKWELL ENGINE", (40, 130), 1, 0.8, (150, 150, 150), 1)

    # Write the frame to the output video file
    out.write(frame)

    cv2.imshow("Blackwell Car Tracker", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"): break


cap.release()
out.release()
cv2.destroyAllWindows()
