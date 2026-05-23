# Advanced Cricket Bowling AI Analysis System

This project is built exactly according to the design and code specified in the provided PDF document. No changes have been made to the original logic or architecture.

## Features Implemented
1. **Pose Detection**: Full-body skeleton tracking using MediaPipe Pose model.
2. **Elbow Angle Detection**: Real-time calculation of the elbow joint angle (using shoulder, elbow, and wrist landmarks).
3. **Bowling Speed Estimation**: Estimates wrist speed in pixels per second.
4. **Ball Trajectory Tracking**: Detects a red bowling ball using HSV color mask and draws its trajectory frame-by-frame.
5. **Release Point Detection**: Tracks distance between wrist and the ball to detect when the ball has been released.
6. **Spin Axis Estimation**: Estimates potential "Off Spin" vs "Leg Spin" based on the wrist angle relative to the elbow.
7. **Foot Landing Analysis**: Compares ankle and knee positions to determine landing balance.
8. **Run-up Rhythm Analysis**: Calculates running average speeds during run-up.
9. **Action Similarity Score**: Calculates a cosine similarity score compared to legendary bowler Jasprit Bumrah's feature vectors.

## Installation & Setup

1. **Install Dependencies**:
   Open your command prompt or terminal in this folder and run:
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare Video Input**:
   Ensure you place your cricket bowling video in this directory and name it `bowling.mp4` (or change the `video_path = "bowling.mp4"` line in `main.py` if you have a different filename).
   *Note: For the ball detection feature, the ball should ideally be red as the code uses an HSV mask specifically targeted at red colors.*

3. **Run the Application**:
   Execute the script using:
   ```bash
   python main.py
   ```

4. **Controls**:
   - Press **`q`** on your keyboard while the display window is active to close the application and clean up.
