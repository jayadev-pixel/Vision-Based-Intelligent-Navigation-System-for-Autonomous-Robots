import csv

import cv2


CSV_LOG_PATH = "robot_vision_log.csv"
WINDOW_NAME = "YOLOv8 Robot Navigation"
FONT = cv2.FONT_HERSHEY_SIMPLEX
TEXT_SCALE = 0.8
TEXT_THICKNESS = 2
ALERT_SCALE = 1.0
ALERT_THICKNESS = 3


def create_csv_logger(log_path):
    """Open the CSV log file and write its header."""
    log_file = open(log_path, "w", newline="", encoding="utf-8")
    csv_writer = csv.DictWriter(
        log_file,
        fieldnames=[
            "frame",
            "object_count",
            "decision",
            "closest_object",
            "behavior_alert",
            "fps",
        ],
    )
    csv_writer.writeheader()
    return log_file, csv_writer


def close_csv_logger(log_file):
    """Close the CSV log file if it is open."""
    if log_file is not None:
        log_file.close()


def write_log_row(csv_writer, frame_index, object_count, decision, obstacle, behavior_alert, fps):
    """Write one frame of evaluation data to the CSV log."""
    obstacle_name = obstacle["class_name"] if obstacle is not None else "none"
    csv_writer.writerow(
        {
            "frame": frame_index,
            "object_count": object_count,
            "decision": decision,
            "closest_object": obstacle_name,
            "behavior_alert": behavior_alert or "none",
            "fps": f"{fps:.2f}",
        }
    )


def draw_regions(frame):
    """Draw left, center, and right guide regions on the frame."""
    frame_height, frame_width = frame.shape[:2]
    left_boundary = frame_width // 3
    right_boundary = (frame_width * 2) // 3

    cv2.line(frame, (left_boundary, 0), (left_boundary, frame_height), (255, 255, 0), 2)
    cv2.line(frame, (right_boundary, 0), (right_boundary, frame_height), (255, 255, 0), 2)


def draw_detected_objects(frame, detected_objects, closest_object):
    """Draw all detected objects and highlight the closest obstacle."""
    for detected_object in detected_objects:
        x1, y1, x2, y2 = detected_object["box"]
        is_closest = detected_object is closest_object
        color = (0, 0, 255) if is_closest else (0, 255, 0)
        label = f"{detected_object['class_name']} {detected_object['confidence']:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 10, 20)),
            FONT,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )


def draw_status(frame, decision, behavior_alert, fps, object_count):
    """Draw the clean UI overlay for decision, metrics, and global alerts."""
    cv2.putText(
        frame,
        f"Decision: {decision}",
        (20, 40),
        FONT,
        TEXT_SCALE,
        (255, 255, 255),
        TEXT_THICKNESS,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Objects: {object_count}",
        (20, 80),
        FONT,
        TEXT_SCALE,
        (255, 255, 255),
        TEXT_THICKNESS,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"FPS: {fps:.2f}",
        (20, 120),
        FONT,
        TEXT_SCALE,
        (255, 255, 255),
        TEXT_THICKNESS,
        cv2.LINE_AA,
    )

    if behavior_alert == "LOITERING":
        alert_text = "LOITERING DETECTED"
    elif behavior_alert == "SUSPICIOUS MOVEMENT":
        alert_text = "SUSPICIOUS MOVEMENT"
    else:
        alert_text = None

    if alert_text is not None:
        cv2.putText(
            frame,
            alert_text,
            (200, 50),
            FONT,
            ALERT_SCALE,
            (0, 255, 255),
            ALERT_THICKNESS,
            cv2.LINE_AA,
        )
