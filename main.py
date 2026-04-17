import argparse
import time

import cv2

from decision import (
    decide_robot_action,
    get_behavior_alert,
    initialize_tracking_state,
    select_closest_object,
    update_person_tracks,
)
from detection import ObjectDetector, filter_person_objects
from utils import (
    CSV_LOG_PATH,
    WINDOW_NAME,
    close_csv_logger,
    create_csv_logger,
    draw_detected_objects,
    draw_regions,
    draw_status,
    write_log_row,
)

def parse_args():
    """Read command-line arguments for the camera source and CSV log path."""
    parser = argparse.ArgumentParser(
        description="Run YOLOv8 real-time surveillance with suspicious activity detection."
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Camera index to use for real-time detection. Default is 0.",
    )
    parser.add_argument(
        "--log-file",
        default=CSV_LOG_PATH,
        help="Path to the CSV file used for logging metrics.",
    )
    return parser.parse_args()


def main():
    """Run the end-to-end AI vision pipeline on a live camera feed."""
    args = parse_args()
    detector = ObjectDetector("yolov8n.pt")
    cap = cv2.VideoCapture(args.camera_index)
    source_name = f"camera index {args.camera_index}"

    if not cap.isOpened():
        print(f"Error: Could not open camera: {source_name}")
        return

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    tracking_state = initialize_tracking_state(source_fps)
    frame_index = 0
    previous_time = time.perf_counter()
    log_file, csv_writer = create_csv_logger(args.log_file)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Video processing finished.")
                break

            frame_index += 1
            detected_objects = detector.detect(frame)
            object_count = len(detected_objects)
            closest_object = select_closest_object(detected_objects)
            person_objects = filter_person_objects(detected_objects)
            update_person_tracks(tracking_state, person_objects, frame.shape[1])

            decision = decide_robot_action(closest_object, frame.shape[1])
            behavior_alert = get_behavior_alert(person_objects)
            center_x = closest_object["center_x"] if closest_object is not None else -1

            current_time = time.perf_counter()
            elapsed_time = max(current_time - previous_time, 1e-6)
            fps = 1.0 / elapsed_time
            previous_time = current_time

            write_log_row(
                csv_writer,
                frame_index=frame_index,
                object_count=object_count,
                decision=decision,
                obstacle=closest_object,
                behavior_alert=behavior_alert,
                fps=fps,
            )

            print(
                f"Frame {frame_index}: center_x={center_x}, width={frame.shape[1]}, "
                f"objects={object_count}, decision={decision}, fps={fps:.2f}"
            )

            display_frame = frame.copy()
            draw_regions(display_frame)
            draw_detected_objects(display_frame, detected_objects, closest_object)
            draw_status(
                display_frame,
                decision=decision,
                behavior_alert=behavior_alert,
                fps=fps,
                object_count=object_count,
            )
            cv2.imshow(WINDOW_NAME, display_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Stopped by user.")
                break
    finally:
        close_csv_logger(log_file)
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
