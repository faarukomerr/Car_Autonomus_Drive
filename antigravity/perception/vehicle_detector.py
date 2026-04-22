"""
antigravity.perception.vehicle_detector — Production vehicle detection and tracking.

Uses YOLOv8 to detect vehicles (COCO classes: car, motorcycle, bus, truck)
with monocular distance estimation and sub-class labeling.

Features:
    - Multi-class detection (car, motorcycle, bus, truck, bicycle)
    - Distance estimation calibrated per vehicle type
    - Relative velocity estimation via temporal distance delta
    - Optional size-based filtering for far-away vehicles
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import structlog

from antigravity.common.data_classes import BoundingBox, DetectedObject, ObjectClass

logger = structlog.get_logger(__name__)

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None  # type: ignore[assignment, misc]


# ─── COCO Vehicle Classes ────────────────────────────────────────────────────

COCO_VEHICLE_CLASSES: Dict[int, str] = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# Calibration: expected bbox height (px at 720p) at 10 meters, per vehicle type
DISTANCE_CALIBRATION: Dict[str, float] = {
    "bicycle": 120.0,
    "car": 180.0,
    "motorcycle": 140.0,
    "bus": 250.0,
    "truck": 230.0,
}


# ─── Configuration ────────────────────────────────────────────────────────────


@dataclass
class VehicleDetectorConfig:
    """Tunable parameters for vehicle detection."""
    model_path: str = "yolov8n.pt"
    confidence_threshold: float = 0.40
    nms_iou: float = 0.45
    device: str = "cpu"
    imgsz: int = 640
    half_precision: bool = False
    # Classes to detect (COCO IDs)
    target_classes: List[int] = field(default_factory=lambda: [1, 2, 3, 5, 7])
    # Minimum bbox area (pixels) — reject tiny detections
    min_bbox_area: float = 800.0
    # Reference distance for calibration
    reference_distance_m: float = 10.0
    # Enable relative velocity estimation
    enable_velocity: bool = True
    velocity_dt: float = 0.05  # seconds between frames (20 Hz default)


# ─── Detector ─────────────────────────────────────────────────────────────────


class VehicleDetector:
    """
    Detects vehicles in camera frames using YOLOv8.

    Usage:
        detector = VehicleDetector()
        detections = detector.detect(frame)  # List[DetectedObject]
    """

    def __init__(self, config: Optional[VehicleDetectorConfig] = None, **kwargs) -> None:
        self._cfg = config or VehicleDetectorConfig(**{
            k: v for k, v in kwargs.items() if hasattr(VehicleDetectorConfig, k)
        })
        self._model: Optional[YOLO] = None  # type: ignore[assignment]
        self._frame_count: int = 0
        # Previous-frame distances for velocity estimation (keyed by approx position)
        self._prev_distances: Dict[str, float] = {}

        if YOLO is not None:
            try:
                self._model = YOLO(self._cfg.model_path)
                if self._cfg.device != "cpu":
                    self._model.to(self._cfg.device)
                logger.info("vehicle_model_loaded",
                            model=self._cfg.model_path,
                            device=self._cfg.device)
            except Exception:
                logger.exception("vehicle_model_load_failed")

    def detect(self, frame: np.ndarray) -> List[DetectedObject]:
        """
        Detect vehicles in a BGR frame.

        Returns:
            List of DetectedObject sorted by distance (nearest first).
        """
        if self._model is None:
            return []

        self._frame_count += 1
        h, w = frame.shape[:2]

        results = self._model(
            frame,
            verbose=False,
            conf=self._cfg.confidence_threshold,
            iou=self._cfg.nms_iou,
            imgsz=self._cfg.imgsz,
            half=self._cfg.half_precision and self._cfg.device != "cpu",
            classes=self._cfg.target_classes,
        )[0]

        detections: List[DetectedObject] = []
        current_distances: Dict[str, float] = {}

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            bbox_area = (x2 - x1) * (y2 - y1)
            if bbox_area < self._cfg.min_bbox_area:
                continue

            vehicle_type = COCO_VEHICLE_CLASSES.get(cls_id, "car")
            bbox_height = y2 - y1
            distance = self._estimate_distance(bbox_height, vehicle_type)

            # Relative velocity estimation
            rel_velocity = 0.0
            pos_key = f"{int((x1+x2)/2)}_{int((y1+y2)/2)}"
            if self._cfg.enable_velocity and pos_key in self._prev_distances:
                prev_dist = self._prev_distances[pos_key]
                rel_velocity = (distance - prev_dist) / self._cfg.velocity_dt
            current_distances[pos_key] = distance

            detections.append(DetectedObject(
                object_class=ObjectClass.VEHICLE,
                bbox=BoundingBox(x_min=x1, y_min=y1, x_max=x2, y_max=y2),
                confidence=conf,
                distance=distance,
                relative_velocity=rel_velocity,
            ))

        self._prev_distances = current_distances
        detections.sort(key=lambda d: d.distance)

        if detections:
            logger.debug("vehicles_detected",
                         count=len(detections),
                         nearest=round(detections[0].distance, 1))

        return detections

    def _estimate_distance(self, bbox_height_px: float, vehicle_type: str) -> float:
        """
        Type-aware monocular distance estimation.

        Uses per-vehicle-type calibration constants for better accuracy.
        """
        if bbox_height_px <= 0:
            return 150.0

        ref_height = DISTANCE_CALIBRATION.get(vehicle_type, 180.0)
        estimated = (ref_height * self._cfg.reference_distance_m) / bbox_height_px
        return max(1.0, min(estimated, 300.0))

    @staticmethod
    def get_vehicle_label(cls_id: int) -> str:
        """Get a human-readable label for a COCO vehicle class."""
        return COCO_VEHICLE_CLASSES.get(cls_id, "vehicle")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def frame_count(self) -> int:
        return self._frame_count
