# AI Robot Vision System

This project is a Python-based AI vision system built with OpenCV and Ultralytics YOLOv8. It uses a live camera feed to detect objects in real time, selects the closest obstacle, makes simple robot navigation decisions, tracks people across frames, flags basic suspicious behavior, and logs evaluation metrics to CSV.

## Project Description

The system simulates an intelligent robot or surveillance assistant by combining:

- Real-time object detection using the pretrained `yolov8n.pt` model
- Obstacle-aware robot decisions based on object position
- Simple person behavior analysis using centroid tracking
- Performance metrics such as FPS and per-frame object count
- CSV logging for research, reporting, and reproducibility

## Technologies Used

- Python
- OpenCV (`cv2`)
- Ultralytics YOLOv8
- CSV logging for experiment results

## Project Structure

```text
AI_Robot_Project/
|-- main.py
|-- detection.py
|-- decision.py
|-- utils.py
|-- README.md
`-- yolov8n.pt
```

## How To Run

1. Install dependencies:

```bash
pip install opencv-python ultralytics
```

2. Make sure `yolov8n.pt` is in the project folder.

3. Run the project with the default camera:

```bash
python main.py
```

4. Run the project with a different camera index if needed:

```bash
python main.py --camera-index 1
```

5. To save the CSV log to a custom file:

```bash
python main.py --log-file results.csv
```

6. Press `q` to exit the video window.

## Sample Output

### On-screen display

```text
Closest obstacle: person
Decision: STOP
Objects: 3
FPS: 21.47
[WARNING] LOITERING DETECTED
```

### Console output

```text
Frame 42: objects=3, decision=STOP, fps=21.47
```

### CSV output

```csv
frame,object_count,decision,closest_object,behavior_alert,fps
42,3,STOP,person,LOITERING,21.47
```

## Features

- Detects multiple object classes from a live camera feed
- Chooses the closest obstacle using bounding box area
- Makes navigation decisions: `MOVE RIGHT`, `MOVE LEFT`, `STOP`, `MOVE FORWARD`
- Tracks people across frames for loitering and suspicious movement alerts
- Displays FPS and object count in real time
- Exports frame-wise experiment data to CSV

## Notes

- The warning emoji may not render perfectly with the default OpenCV font on every system.
- For best results, use a stable camera position, clear lighting, and visible subjects.
