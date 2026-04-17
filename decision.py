import math


DEFAULT_DECISION = "MOVE FORWARD"
LOITERING_FRAMES_THRESHOLD = 100
MAX_MISSING_FRAMES = 10
NOISE_MOVEMENT_THRESHOLD = 10
POSITION_RADIUS_THRESHOLD = 50
SUSPICIOUS_MOVEMENT_RATIO = 0.12
TRACK_MATCH_DISTANCE = 100


def initialize_tracking_state(source_fps):
    """Create the mutable state used for simple person tracking."""
    return {
        "tracks": {},
        "next_track_id": 1,
        "loitering_frames_threshold": LOITERING_FRAMES_THRESHOLD,
    }


def select_closest_object(detected_objects):
    """Choose the closest obstacle using the largest bounding box area."""
    if not detected_objects:
        return None
    return max(detected_objects, key=lambda item: item["area"])


def get_region(center_x, frame_width):
    """Map a horizontal position to the left, center, or right region."""
    left_boundary = frame_width // 3
    right_boundary = (frame_width * 2) // 3

    if center_x < left_boundary:
        return "left"
    if center_x > right_boundary:
        return "right"
    return "center"


def calculate_centroid(box):
    """Return the center point of a bounding box."""
    x1, y1, x2, y2 = box
    return ((x1 + x2) // 2, (y1 + y2) // 2)


def update_person_tracks(tracking_state, person_objects, frame_width):
    """Track people across frames and assign simple behavior alerts."""
    tracks = tracking_state["tracks"]
    unmatched_track_ids = set(tracks.keys())
    movement_threshold = max(40, int(frame_width * SUSPICIOUS_MOVEMENT_RATIO))

    for person_object in person_objects:
        centroid = calculate_centroid(person_object["box"])
        best_track_id = None
        best_distance = TRACK_MATCH_DISTANCE

        for track_id in unmatched_track_ids:
            distance = math.dist(centroid, tracks[track_id]["centroid"])
            if distance < best_distance:
                best_distance = distance
                best_track_id = track_id

        region = get_region(centroid[0], frame_width)

        if best_track_id is None:
            track_id = tracking_state["next_track_id"]
            tracks[track_id] = {
                "centroid": centroid,
                "initial_position": centroid,
                "last_position": centroid,
                "region": region,
                "frame_count": 1,
                "missing_frames": 0,
            }
            tracking_state["next_track_id"] += 1
            person_object["track_id"] = track_id
            person_object["alert"] = None
            continue

        track = tracks[best_track_id]
        unmatched_track_ids.remove(best_track_id)
        movement_distance = math.dist(centroid, track["last_position"])
        distance_from_initial = math.dist(centroid, track["initial_position"])

        if movement_distance >= movement_threshold:
            alert = "SUSPICIOUS MOVEMENT"
            track["initial_position"] = centroid
            track["frame_count"] = 1
        else:
            alert = None

        stable_region = track["region"] == region
        stable_position = distance_from_initial <= POSITION_RADIUS_THRESHOLD
        small_movement = movement_distance < NOISE_MOVEMENT_THRESHOLD

        if not stable_region or not stable_position:
            track["region"] = region
            track["initial_position"] = centroid
            track["frame_count"] = 1
        elif small_movement:
            track["frame_count"] += 1
        else:
            # Natural movement inside the region updates the reference position
            # without counting toward loitering.
            track["initial_position"] = centroid
            track["frame_count"] = 1

        track["centroid"] = centroid
        track["last_position"] = centroid
        track["missing_frames"] = 0

        if (
            alert is None
            and small_movement
            and stable_region
            and stable_position
            and track["frame_count"] > tracking_state["loitering_frames_threshold"]
        ):
            alert = "LOITERING"

        person_object["track_id"] = best_track_id
        person_object["alert"] = alert

    for track_id in list(unmatched_track_ids):
        tracks[track_id]["missing_frames"] += 1
        if tracks[track_id]["missing_frames"] > MAX_MISSING_FRAMES:
            del tracks[track_id]


def decide_robot_action(obstacle, frame_width):
    """Return the robot decision based on the closest obstacle position."""
    if obstacle is None:
        return DEFAULT_DECISION

    center_x = obstacle["center_x"]

    if center_x < frame_width // 3:
        return "MOVE RIGHT"
    if center_x > (2 * frame_width) // 3:
        return "MOVE LEFT"
    return "STOP"


def get_behavior_alert(person_objects):
    """Return the highest-priority alert across all tracked people."""
    alerts = [person_object.get("alert") for person_object in person_objects]
    if "SUSPICIOUS MOVEMENT" in alerts:
        return "SUSPICIOUS MOVEMENT"
    if "LOITERING" in alerts:
        return "LOITERING"
    return None
