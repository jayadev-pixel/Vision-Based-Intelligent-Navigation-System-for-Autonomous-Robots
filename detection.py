from ultralytics import YOLO


PERSON_CLASS_NAME = "person"


class ObjectDetector:
    """Wrap the YOLO model and return parsed detections for each frame."""

    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def detect(self, frame):
        """Run detection on a frame and return normalized object dictionaries."""
        results = self.model(frame, verbose=False)
        return parse_detections(results[0])


def parse_detections(result):
    """Convert YOLO output into plain Python dictionaries."""
    detected_objects = []

    for box in result.boxes:
        class_id = int(box.cls[0])
        class_name = result.names[class_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        confidence = float(box.conf[0])
        area = max(0, x2 - x1) * max(0, y2 - y1)

        detected_objects.append(
            {
                "box": (x1, y1, x2, y2),
                "class_id": class_id,
                "class_name": class_name,
                "confidence": confidence,
                "area": area,
                "center_x": (x1 + x2) // 2,
            }
        )

    return detected_objects


def filter_person_objects(detected_objects):
    """Return only people for behavior analysis."""
    return [
        detected_object
        for detected_object in detected_objects
        if detected_object["class_name"] == PERSON_CLASS_NAME
    ]
