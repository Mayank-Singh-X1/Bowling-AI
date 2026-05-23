# =========================================================
# ADVANCED CRICKET BOWLING AI ANALYSIS SYSTEM
# =========================================================
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import math
from collections import deque

# =========================================================
# CONSTANTS & CONFIGURATION
# =========================================================
MODEL_PATH = "pose_landmarker_full.task"
VIDEO_PATH = "bowling.mp4"
OUTPUT_PATH = "output_analysis.mp4"

# Pose landmark indices
RIGHT_SHOULDER = 12
RIGHT_ELBOW = 14
RIGHT_WRIST = 16
RIGHT_HIP = 24
RIGHT_KNEE = 26
RIGHT_ANKLE = 28

# Standard skeleton connections for visualization
SKELETON_CONNECTIONS = [
    # Right arm
    (12, 14), (14, 16),
    # Left arm
    (11, 13), (13, 15),
    # Torso
    (11, 12), (12, 24), (24, 23), (23, 11),
    # Right leg
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
    # Left leg
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31)
]

# Bumrah reference features: [elbow_angle, wrist_angle, release_height_ratio]
BUMRAH_FEATURES = np.array([165.0, 45.0, 2.2])

# =========================================================
# HELPER FUNCTIONS
# =========================================================
def calculate_angle(a, b, c):
    """Calculate the angle between three points a, b, and c (at vertex b)."""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    angle = np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))
    return int(angle)

def calculate_distance(p1, p2):
    """Calculate Euclidean distance between two points."""
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

def cosine_similarity(a, b):
    """Compute cosine similarity between two feature vectors."""
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)

def draw_sleek_skeleton(frame, landmarks, w, h):
    """Draw a professional, high-fidelity anti-aliased skeleton."""
    points = {}
    for idx in range(33):
        if idx < len(landmarks):
            lm = landmarks[idx]
            px = int(lm.x * w)
            py = int(lm.y * h)
            points[idx] = (px, py)

    # Draw connection lines
    for p1, p2 in SKELETON_CONNECTIONS:
        if p1 in points and p2 in points:
            # Semi-transparent neon green bones
            cv2.line(frame, points[p1], points[p2], (0, 255, 100), 2, cv2.LINE_AA)

    # Draw joint indicators
    for idx, pt in points.items():
        # Highlight analyzed joints (right shoulder, elbow, wrist, hip, knee, ankle)
        if idx in [RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE]:
            # Sleek glowing concentric circles
            cv2.circle(frame, pt, 8, (0, 0, 255), -1, cv2.LINE_AA)       # Solid red center
            cv2.circle(frame, pt, 12, (0, 165, 255), 1, cv2.LINE_AA)    # Glowing orange boundary
        else:
            cv2.circle(frame, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)   # Solid white center
            cv2.circle(frame, pt, 5, (0, 255, 100), 1, cv2.LINE_AA)      # Green boundary

# =========================================================
# MAIN EXECUTION
# =========================================================
def main():
    print("Initializing Cricket Bowling AI Analysis System...")
    
    # Open Video Source
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Error: Could not open input video file at '{VIDEO_PATH}'")
        return
        
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or math.isnan(fps):
        fps = 30.0
    frame_duration_ms = 1000.0 / fps
    frame_time_step = 1.0 / fps
    
    print(f"Loaded video '{VIDEO_PATH}' with {fps:.2f} FPS")

    # Variables for tracking
    trajectory_points = deque(maxlen=100)
    prev_wrist = None
    runup_speeds = []
    release_detected = False
    max_wrist_speed = 0.0
    frame_index = 0
    
    # Video Writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = None

    # Initialize MediaPipe Tasks Pose Landmarker
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO
    )

    print("Loading AI Model and starting analysis...")
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break
                
            h, w, _ = frame.shape
            
            # Setup Video Writer on first frame
            if out is None:
                out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (w, h))
            
            # Convert frame to RGB and mp.Image for MediaPipe
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            
            # Run Pose Inference
            timestamp_ms = int(frame_index * frame_duration_ms)
            results = landmarker.detect_for_video(mp_image, timestamp_ms)
            frame_index += 1

            # =====================================================
            # BALL DETECTION (Red Ball Tracking)
            # =====================================================
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            
            # Define red color HSV masks (merging both low and high ranges of red)
            lower_red1 = np.array([0, 120, 70])
            upper_red1 = np.array([10, 255, 255])
            lower_red2 = np.array([170, 120, 70])
            upper_red2 = np.array([180, 255, 255])
            
            mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
            mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
            mask = cv2.bitwise_or(mask1, mask2)
            
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            ball_center = None
            largest_contour_area = 0
            
            # Filter largest valid red contour
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > 100 and area > largest_contour_area:
                    largest_contour_area = area
                    bx, by, bw, bh = cv2.boundingRect(contour)
                    ball_center = (bx + bw // 2, by + bh // 2)
            
            if ball_center is not None:
                trajectory_points.append(ball_center)
                # Draw glowing ball indicator
                cv2.circle(frame, ball_center, 8, (255, 255, 0), -1, cv2.LINE_AA)
                cv2.circle(frame, ball_center, 12, (255, 255, 255), 2, cv2.LINE_AA)
                
            # Draw smooth delivery trajectory
            for i in range(1, len(trajectory_points)):
                cv2.line(frame, trajectory_points[i - 1], trajectory_points[i], (255, 100, 0), 3, cv2.LINE_AA)

            # =====================================================
            # POSE ANALYSIS & METRICS
            # =====================================================
            elbow_angle = 180
            wrist_angle = 0
            speed_kmh = 0.0
            spin_type = "Tracking..."
            landing_status = "Tracking..."
            avg_runup = 0.0
            similarity_percent = 0
            
            if results.pose_landmarks and len(results.pose_landmarks) > 0:
                landmarks = results.pose_landmarks[0]
                
                # Fetch key pixel positions
                def get_pixels(lm):
                    return [lm.x * w, lm.y * h]
                    
                shoulder = get_pixels(landmarks[RIGHT_SHOULDER])
                elbow = get_pixels(landmarks[RIGHT_ELBOW])
                wrist = get_pixels(landmarks[RIGHT_WRIST])
                hip = get_pixels(landmarks[RIGHT_HIP])
                knee = get_pixels(landmarks[RIGHT_KNEE])
                ankle = get_pixels(landmarks[RIGHT_ANKLE])
                
                # 1. Elbow angle calculation
                elbow_angle = calculate_angle(shoulder, elbow, wrist)
                
                # 2. Dynamic 2D speed tracking with dynamic scaling
                torso_pixels = calculate_distance(shoulder, hip)
                if torso_pixels > 10:
                    # Scale based on human torso average length of 0.6m
                    pixels_per_meter = torso_pixels / 0.6
                    
                    if prev_wrist is not None:
                        distance_pixels = calculate_distance(wrist, prev_wrist)
                        distance_meters = distance_pixels / pixels_per_meter
                        speed_mps = distance_meters / frame_time_step
                        speed_kmh = speed_mps * 3.6
                        
                        # Soft cap on tracking noise
                        if speed_kmh > 180:
                            speed_kmh = max_wrist_speed
                    prev_wrist = wrist
                else:
                    prev_wrist = wrist
                    
                if speed_kmh > max_wrist_speed:
                    max_wrist_speed = speed_kmh
                    
                # 3. Kinematic + Tracking Release Point Detection
                biomechanical_release = wrist[1] < shoulder[1] - 40 # Wrist high above shoulder
                
                if ball_center is not None:
                    release_distance = calculate_distance((int(wrist[0]), int(wrist[1])), ball_center)
                    if release_distance > 120 or biomechanical_release:
                        release_detected = True
                elif biomechanical_release:
                    release_detected = True
                    
                # 4. Wrist spin axis estimation
                wrist_angle = int(np.degrees(np.arctan2(wrist[1] - elbow[1], wrist[0] - elbow[0])))
                if wrist_angle > 0:
                    spin_type = "Possible Off Spin"
                else:
                    spin_type = "Possible Leg Spin"
                    
                # 5. Foot Landing analysis
                stability = abs(ankle[0] - knee[0])
                if stability < 40:
                    landing_status = "Balanced Landing"
                else:
                    landing_status = "Unbalanced"
                    
                # 6. Run-up speed tracking
                runup_speeds.append(speed_kmh)
                if len(runup_speeds) > 30:
                    runup_speeds.pop(0)
                avg_runup = np.mean(runup_speeds)
                
                # 7. Bumrah action similarity score
                torso_pixels = max(torso_pixels, 1.0)
                wrist_height_ratio = (shoulder[1] - wrist[1]) / torso_pixels
                current_features = np.array([elbow_angle, abs(wrist_angle), wrist_height_ratio])
                similarity = cosine_similarity(current_features, BUMRAH_FEATURES)
                similarity_percent = int(similarity * 100)
                similarity_percent = max(0, min(100, similarity_percent))
                
                # Draw high fidelity skeleton overlay
                draw_sleek_skeleton(frame, landmarks, w, h)

            # =====================================================
            # TELEMETRY DASHBOARD SIDEBAR (Left overlay)
            # =====================================================
            sidebar_w = 340
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (sidebar_w, h), (15, 23, 42), -1) # Elegant slate-900
            cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
            
            # Neatly align sidebar divider line
            cv2.line(frame, (sidebar_w, 0), (sidebar_w, h), (0, 255, 100), 2, cv2.LINE_AA)
            
            font = cv2.FONT_HERSHEY_SIMPLEX
            
            # Header Title
            cv2.putText(frame, "BOWLING AI ANALYSIS", (20, 40), font, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, "TELEMETRY SYSTEM v2.0", (20, 60), font, 0.4, (148, 163, 184), 1, cv2.LINE_AA)
            cv2.line(frame, (20, 75), (sidebar_w - 20, 75), (51, 65, 85), 1, cv2.LINE_AA)
            
            # Speed Meter
            cv2.putText(frame, "WRIST SPEED", (20, 105), font, 0.45, (148, 163, 184), 1, cv2.LINE_AA)
            speed_text = f"{int(speed_kmh)} km/h" if speed_kmh > 0 else "0 km/h"
            cv2.putText(frame, speed_text, (20, 150), font, 1.3, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(frame, f"MAX: {int(max_wrist_speed)} km/h", (20, 175), font, 0.45, (0, 255, 100), 1, cv2.LINE_AA)
            cv2.line(frame, (20, 190), (sidebar_w - 20, 190), (51, 65, 85), 1, cv2.LINE_AA)
            
            # Pose Stats
            cv2.putText(frame, "KINEMATICS & POSE", (20, 215), font, 0.45, (148, 163, 184), 1, cv2.LINE_AA)
            cv2.putText(frame, f"Elbow Angle: {elbow_angle} deg", (20, 240), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, f"Wrist Angle: {wrist_angle} deg", (20, 265), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, f"Stability: {landing_status}", (20, 290), font, 0.5, (0, 255, 100) if "Balanced" in landing_status else (0, 165, 255), 1, cv2.LINE_AA)
            cv2.line(frame, (20, 305), (sidebar_w - 20, 305), (51, 65, 85), 1, cv2.LINE_AA)
            
            # Delivery Stats
            cv2.putText(frame, "DELIVERY METRICS", (20, 330), font, 0.45, (148, 163, 184), 1, cv2.LINE_AA)
            cv2.putText(frame, f"Spin Axis: {spin_type}", (20, 355), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            
            # Release Indicator
            cv2.putText(frame, "Release Status:", (20, 385), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            if release_detected:
                cv2.rectangle(frame, (150, 372), (280, 392), (0, 0, 255), -1)
                cv2.putText(frame, "RELEASED", (165, 387), font, 0.45, (255, 255, 255), 2, cv2.LINE_AA)
            else:
                cv2.rectangle(frame, (150, 372), (280, 392), (0, 165, 255), -1)
                cv2.putText(frame, "TRACKING", (170, 387), font, 0.45, (255, 255, 255), 2, cv2.LINE_AA)
                
            cv2.putText(frame, f"Run-up Avg: {int(avg_runup)} km/h", (20, 415), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.line(frame, (20, 430), (sidebar_w - 20, 430), (51, 65, 85), 1, cv2.LINE_AA)
            
            # Bumrah Similarity Progress Bar
            cv2.putText(frame, "LEGEND SIMILARITY", (20, 455), font, 0.45, (148, 163, 184), 1, cv2.LINE_AA)
            cv2.putText(frame, f"Bumrah Match: {similarity_percent}%", (20, 480), font, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
            
            bx, by, bw, bh = 20, 495, 280, 10
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (30, 41, 59), -1)
            cv2.rectangle(frame, (bx, by), (bx + int(bw * (similarity_percent / 100.0)), by + bh), (0, 255, 100), -1)

            # Write Frame to Video output file
            out.write(frame)

            # Show GUI Display
            cv2.imshow("Advanced Bowling AI Analysis", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Analysis stopped by user ('q' pressed).")
                break

    # Cleanup
    print("Completing analysis and saving results...")
    cap.release()
    if out is not None:
        out.release()
    cv2.destroyAllWindows()
    print(f"Success! Analyzed output video saved as '{OUTPUT_PATH}'")

if __name__ == "__main__":
    main()
