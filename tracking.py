import cv2
import numpy as np
MAX_LOST_FRAMES = 12
IOU_THRESHOLD = 0.2
MAX_CENTER_DISTANCE = 0.35
def calculate_iou(
    box_a,
    box_b
):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(
        ax1,
        bx1
    )
    iy1 = max(
        ay1,
        by1
    )
    ix2 = min(
        ax2,
        bx2
    )
    iy2 = min(
        ay2,
        by2
    )
    iw = max(
        0,
        ix2 - ix1
    )
    ih = max(
        0,
        iy2 - iy1
    )
    intersection = (
        iw * ih
    )
    area_a = (
        max(
            0,
            ax2 - ax1
        )
        *
        max(
            0,
            ay2 - ay1
        )
    )
    area_b = (
        max(
            0,
            bx2 - bx1
        )
        *
        max(
            0,
            by2 - by1
        )
    )
    union = (
        area_a
        + area_b
        - intersection
    )
    if union <= 0:
        return 0.0
    return (
        intersection / union
    )
def center_distance_ratio(
    box_a,
    box_b
):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    acx = (
        ax1 + ax2
    ) / 2
    acy = (
        ay1 + ay2
    ) / 2
    bcx = (
        bx1 + bx2
    ) / 2
    bcy = (
        by1 + by2
    ) / 2
    distance = np.sqrt(
        (
            acx - bcx
        ) ** 2
        +
        (
            acy - bcy
        ) ** 2
    )
    aw = max(
        1,
        ax2 - ax1
    )
    ah = max(
        1,
        ay2 - ay1
    )
    diagonal = np.sqrt(
        aw ** 2
        +
        ah ** 2
    )
    return (
        distance / diagonal
    )
class Track:
    def __init__(
        self,
        bbox,
        confidence,
        class_name,
        track_id
    ):
        self.track_id = track_id
        self.bbox = np.array(
            bbox,
            dtype=np.float32
        )
        self.confidence = confidence
        self.class_name = class_name
        self.lost = 0
        self.age = 1
        self.hits = 1
        self.kalman = cv2.KalmanFilter(
            8,
            4
        )
        self.kalman.transitionMatrix = np.array(
            [
                [1,0,0,0,1,0,0,0],
                [0,1,0,0,0,1,0,0],
                [0,0,1,0,0,0,1,0],
                [0,0,0,1,0,0,0,1],
                [0,0,0,0,1,0,0,0],
                [0,0,0,0,0,1,0,0],
                [0,0,0,0,0,0,1,0],
                [0,0,0,0,0,0,0,1]
            ],
            dtype=np.float32
        )
        self.kalman.measurementMatrix = np.array(
            [
                [1,0,0,0,0,0,0,0],
                [0,1,0,0,0,0,0,0],
                [0,0,1,0,0,0,0,0],
                [0,0,0,1,0,0,0,0]
            ],
            dtype=np.float32
        )
        self.kalman.processNoiseCov = (
            np.eye(
                8,
                dtype=np.float32
            )
            * 0.03
        )
        self.kalman.measurementNoiseCov = (
            np.eye(
                4,
                dtype=np.float32
            )
            * 0.08
        )
        self.kalman.errorCovPost = (
            np.eye(
                8,
                dtype=np.float32
            )
        )
        x1, y1, x2, y2 = self.bbox
        cx = (
            x1 + x2
        ) / 2
        cy = (
            y1 + y2
        ) / 2
        w = (
            x2 - x1
        )
        h = (
            y2 - y1
        )
        self.kalman.statePost = np.array(
            [
                [cx],
                [cy],
                [w],
                [h],
                [0],
                [0],
                [0],
                [0]
            ],
            dtype=np.float32
        )
    def predict(self):
        prediction = (
            self.kalman.predict()
        )
        cx = float(
            prediction[0, 0]
        )
        cy = float(
            prediction[1, 0]
        )
        w = max(
            2.0,
            float(
                prediction[2, 0]
            )
        )
        h = max(
            2.0,
            float(
                prediction[3, 0]
            )
        )
        self.bbox = np.array(
            [
                cx - w / 2,
                cy - h / 2,
                cx + w / 2,
                cy + h / 2
            ],
            dtype=np.float32
        )
        self.age += 1
        self.lost += 1
        return self.bbox
    def update(
        self,
        bbox,
        confidence,
        class_name
    ):
        x1, y1, x2, y2 = bbox
        cx = (
            x1 + x2
        ) / 2
        cy = (
            y1 + y2
        ) / 2
        w = (
            x2 - x1
        )
        h = (
            y2 - y1
        )
        measurement = np.array(
            [
                [cx],
                [cy],
                [w],
                [h]
            ],
            dtype=np.float32
        )
        self.kalman.correct(
            measurement
        )
        self.bbox = np.array(
            bbox,
            dtype=np.float32
        )
        self.confidence = confidence
        self.class_name = class_name
        self.lost = 0
        self.hits += 1
class MultiObjectTracker:
    def __init__(
        self,
        name
    ):
        self.name = name
        self.tracks = []
        self.next_id = 1
    def predict(self):
        for track in self.tracks:
            track.predict()
    def update(
        self,
        detections
    ):
        if len(self.tracks) == 0:
            for detection in detections:
                self.create_track(
                    detection
                )
            return
        candidates = []
        for ti, track in enumerate(
            self.tracks
        ):
            for di, detection in enumerate(
                detections
            ):
                if (
                    track.class_name
                    != detection["class"]
                ):
                    continue
                iou = calculate_iou(
                    track.bbox,
                    detection["bbox"]
                )
                distance = (
                    center_distance_ratio(
                        track.bbox,
                        detection["bbox"]
                    )
                )
                if (
                    iou >= IOU_THRESHOLD
                    or
                    distance
                    <= MAX_CENTER_DISTANCE
                ):
                    score = (
                        iou
                        -
                        0.15 * distance
                    )
                    candidates.append(
                        (
                            score,
                            ti,
                            di
                        )
                    )
        candidates.sort(
            reverse=True
        )
        used_tracks = set()
        used_detections = set()
        for (
            score,
            ti,
            di
        ) in candidates:
            if ti in used_tracks:
                continue
            if di in used_detections:
                continue
            self.tracks[
                ti
            ].update(
                detections[
                    di
                ]["bbox"],
                detections[
                    di
                ]["confidence"],
                detections[
                    di
                ]["class"]
            )
            used_tracks.add(
                ti
            )
            used_detections.add(
                di
            )
        self.tracks = [
            track
            for track in self.tracks
            if track.lost
            <= MAX_LOST_FRAMES
        ]
        for di, detection in enumerate(
            detections
        ):
            if di not in used_detections:
                self.create_track(
                    detection
                )
    def create_track(
        self,
        detection
    ):
        track = Track(
            detection["bbox"],
            detection["confidence"],
            detection["class"],
            self.next_id
        )
        self.next_id += 1
        self.tracks.append(
            track
        )
