"""
antigravity.perception.pedestrian_detector — Production pedestrian detection.

Uses YOLOv8 to detect persons (COCO class 0) with monocular distance estimation
calibrated for typical driving-camera geometry.

Pipeline:
    1. YOLOv8 inference on full frame
    2. Filter for person class (COCO ID 0)
    3. Apply confidence threshold + NMS IoU
    4. Estimate distance from bounding-box height ratio
    5. Assign danger level based on proximity
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import List, Optional

import numpy as np
import structlog

from antigravity.common.data_classes import BoundingBox, DetectedObject, ObjectClass

logger = structlog.get_logger(__name__)

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None  # type: ignore[assignment, misc]


# ─── Configuration ────────────────────────────────────────────────────────────


class DangerLevel(Enum):
    """Pedestrian proximity danger classification."""
    SAFE = auto()       # > 20 m
    CAUTION = auto()    # 10 – 20 m
    WARNING = auto()    # 5 – 10 m
    CRITICAL = auto()   # < 5 m


@dataclass
class PedestrianDetectorConfig:
    """Tunable parameters for pedestrian detection."""
    model_path: str = "yolov8n.pt"
    confidence_threshold: float = 0.45
    nms_iou: float = 0.45
    device: str = "cpu"
    # Distance estimation calibration
    # reference_height_px: expected bbox height (in pixels) at reference_distance_m
    reference_height_px: float = 300.0
    reference_distance_m: float = 5.0
    # Inference optimization
    imgsz: int = 640        # resize to this before inference
    half_precision: bool = False   # FP16 on CUDA
    # Danger thresholds (meters)
    danger_critical: float = 5.0
    danger_warning: float = 10.0
    danger_caution: float = 20.0


# ─── Detector ─────────────────────────────────────────────────────────────────


class PedestrianDetector:
    """
    Detects pedestrians in camera frames using YOLOv8.

    Usage:
        detector = PedestrianDetector()
        detections = detector.detect(frame)        # List[DetectedObject]
        danger = detector.classify_danger(det)      # DangerLevel
    """

    PERSON_CLASS_ID = 0  # COCO class index for 'person'

    def __init__(self, config: Optional[PedestrianDetectorConfig] = None, **kwargs) -> None:
        self._cfg = config or PedestrianDetectorConfig(**{
            k: v for k, v in kwargs.items() if hasattr(PedestrianDetectorConfig, k)
        })
        self._model: Optional[YOLO] = None  # type: ignore[assignment]
        self._frame_count: int = 0

        if YOLO is not None:
            try:
                self._model = YOLO(self._cfg.model_path)
                if self._cfg.device != "cpu":
                    self._model.to(self._cfg.device)
                logger.info("pedestrian_model_loaded",
                            model=self._cfg.model_path,
                            device=self._cfg.device)
            except Exception:
                logger.exception("pedestrian_model_load_failed")

    def detect(self, frame: np.ndarray) -> List[DetectedObject]:
        """
        Detect pedestrians in a BGR frame.

        Args:
            frame: Input image (H × W × 3, uint8, BGR).

        Returns:
            List of DetectedObject with class=PEDESTRIAN, sorted by distance (nearest first).
        """
        if self._model is None:
            return []

        self._frame_count += 1
        h, w = frame.shape[:2]

        # Run inference
        results = self._model(
            frame,
            verbose=False,
            conf=self._cfg.confidence_threshold,
            iou=self._cfg.nms_iou,
            imgsz=self._cfg.imgsz,
            half=self._cfg.half_precision and self._cfg.device != "cpu",
            classes=[self.PERSON_CLASS_ID],
        )[0]

        detections: List[DetectedObject] = []

        for box in results.boxes:
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            bbox_height = y2 - y1

            # Skip tiny detections (likely noise)
            if bbox_height < 20 or (x2 - x1) < 10:
                continue

            distance = self._estimate_distance(bbox_height, h)

            detections.append(DetectedObject(
                object_class=ObjectClass.PEDESTRIAN,
                bbox=BoundingBox(x_min=x1, y_min=y1, x_max=x2, y_max=y2),
                confidence=conf,
                distance=distance,
            ))

        # Sort by distance (nearest first — most important for planning)
        detections.sort(key=lambda d: d.distance)

        if detections:
            logger.debug("pedestrians_detected",
                         count=len(detections),
                         nearest=round(detections[0].distance, 1))

        return detections

    def classify_danger(self, detection: DetectedObject) -> DangerLevel:
        """Classify the danger level of a detected pedestrian."""
        d = detection.distance
        if d < self._cfg.danger_critical:
            return DangerLevel.CRITICAL
        elif d < self._cfg.danger_warning:
            return DangerLevel.WARNING
        elif d < self._cfg.danger_caution:
            return DangerLevel.CAUTION
        return DangerLevel.SAFE

    def _estimate_distance(self, bbox_height_px: float, frame_height: int) -> float:
        """
        Monocular distance estimation from bounding-box height.

        Uses the pinhole camera model approximation:
            distance = (ref_height × ref_distance) / bbox_height

        The reference values are calibrated for a typical dashcam at 720p.
        """
        if bbox_height_px <= 0:
            return 100.0
        estimated = (self._cfg.reference_height_px * self._cfg.reference_distance_m) / bbox_height_px
        return max(0.5, min(estimated, 200.0))  # clamp to [0.5, 200] meters

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def frame_count(self) -> int:
        return self._frame_count
