import cv2
import numpy as np
from ultralytics import YOLO

# --- CONFIGURATION ---
REAL_WORLD_LENGTH = 30  # meters (length of the trapezoid you defined)
REAL_WORLD_WIDTH = 10   # meters (width of the lane/road segment)
SOURCE = np.float32([[450, 400], [830, 400], [1100, 700], [180, 700]]) # Trapezoid
TARGET = np.float32([[0, 0], [400, 0], [400, 600], [0, 600]])       # Rectangle

# Calculate Transformation Matrix
M = cv2.getPerspectiveTransform(SOURCE, TARGET)

model = YOLO("yolo11n.pt")
cap = cv2.VideoCapture("traffic_video.mp4")
fps = cap.get(cv2.CAP_PROP_FPS)

# To store the previous positions of cars to calculate displacement
track_history = {}

def estimate_speed(p1, p2, fps):
    # Map points to Bird's Eye View
    pts = np.array([p1, p2], dtype="float32").reshape(-1, 1, 2)
    transformed_pts = cv2.perspectiveTransform(pts, M).squeeze()
    
    # Distance in 'Target' pixels
    d_pixels = np.linalg.norm(transformed_pts[0] - transformed_pts[1])
    
    # Scale: meters per pixel (600px = 30m, so 1px = 0.05m)
    m_per_px = REAL_WORLD_LENGTH / 600 
    distance_meters = d_pixels * m_per_px
    
    # Speed = distance / time (time = 1/fps)
    speed_mps = distance_meters * fps
    return speed_mps * 3.6  # Convert m/s to km/h

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy().astype(int)

        for box, track_id in zip(boxes, ids):
            x1, y1, x2, y2 = box
            center_bottom = (int((x1 + x2) / 2), int(y2)) # Use base of car

            if track_id in track_history:
                prev_center = track_history[track_id]
                speed = estimate_speed(prev_center, center_bottom, fps)
                
                # Display Speed on Frame
                cv2.putText(frame, f"ID:{track_id} {int(speed)} km/h", (int(x1), int(y1)-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            track_history[track_id] = center_bottom

    cv2.imshow("Blackwell Speed Tracker", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"): break

cap.release()
cv2.destroyAllWindows()