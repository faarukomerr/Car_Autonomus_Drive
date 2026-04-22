"""
antigravity.perception.object_detector — Unified multi-class object detection.

Orchestrates all YOLO-based detectors into a single, efficient pipeline.
Shares a single YOLOv8 model instance across all object types to avoid
redundant inference — each detector filters by class from one shared pass.

Features:
    - Single-model inference for pedestrians + vehicles + traffic signs
    - Per-class distance calibration and post-processing
    - Rich visualization with color-coded bounding boxes
    - Performance metrics (inference time, throughput)
    - Configurable class filtering

Architecture:
    ┌──────────────┐
    │  BGR Frame   │
    └──────┬───────┘
           │
    ┌──────▼───────┐    One YOLO call for ALL classes
    │  YOLOv8      │    ─────────────────────────────
    │  (shared)    │    Classes: person, car, truck,
    └──────┬───────┘    bus, motorcycle, bicycle,
           │            stop sign, traffic light
    ┌──────▼───────┐
    │  Class       │
    │  Router      │
    ├──────┬───────┤
    │      │       │
    ▼      ▼       ▼
   PED   VEH    SIGN    ← per-class post-processing
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import structlog

from antigravity.common.data_classes import (
    BoundingBox,
    DetectedObject,
    ObjectClass,
    SignType,
)

logger = structlog.get_logger(__name__)

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None  # type: ignore[assignment, misc]


# ─── COCO Class Mapping ──────────────────────────────────────────────────────

COCO_CLASSES = {
    0: ("person", ObjectClass.PEDESTRIAN),
    1: ("bicycle", ObjectClass.VEHICLE),
    2: ("car", ObjectClass.VEHICLE),
    3: ("motorcycle", ObjectClass.VEHICLE),
    5: ("bus", ObjectClass.VEHICLE),
    7: ("truck", ObjectClass.VEHICLE),
    9: ("traffic light", ObjectClass.TRAFFIC_LIGHT),
    11: ("stop sign", ObjectClass.TRAFFIC_SIGN),
}

# Distance calibration: bbox_height (px at 720p) @ 10 meters
DISTANCE_CALIBRATION: Dict[int, float] = {
    0: 150.0,   # person
    1: 120.0,   # bicycle
    2: 180.0,   # car
    3: 140.0,   # motorcycle
    5: 250.0,   # bus
    7: 230.0,   # truck
    9: 60.0,    # traffic light
    11: 80.0,   # stop sign
}

# Visualization colors (BGR)
CLASS_COLORS: Dict[ObjectClass, Tuple[int, int, int]] = {
    ObjectClass.PEDESTRIAN: (0, 0, 255),      # Red
    ObjectClass.VEHICLE: (255, 165, 0),        # Orange
    ObjectClass.TRAFFIC_SIGN: (0, 255, 255),   # Yellow
    ObjectClass.TRAFFIC_LIGHT: (0, 255, 0),    # Green
    ObjectClass.CYCLIST: (255, 0, 255),        # Magenta
    ObjectClass.UNKNOWN: (128, 128, 128),      # Gray
}


# ─── Configuration ────────────────────────────────────────────────────────────


@dataclass
class ObjectDetectorConfig:
    """Configuration for the unified object detector."""
    model_path: str = "yolov8n.pt"
    device: str = "cpu"
    confidence_threshold: float = 0.40
    nms_iou: float = 0.45
    imgsz: int = 640
    half_precision: bool = False
    # Which COCO classes to detect
    target_classes: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 5, 7, 9, 11])
    # Minimum bbox area to accept
    min_bbox_area: float = 400.0
    # Distance calibration reference distance
    reference_distance_m: float = 10.0
    # Visualization
    bbox_thickness: int = 2
    font_scale: float = 0.5
    show_distance: bool = True
    show_confidence: bool = True


# ─── Performance Metrics ──────────────────────────────────────────────────────


@dataclass
class DetectionMetrics:
    """Performance metrics from a single detection pass."""
    inference_time_ms: float = 0.0
    postprocess_time_ms: float = 0.0
    total_time_ms: float = 0.0
    num_detections: int = 0
    num_pedestrians: int = 0
    num_vehicles: int = 0
    num_signs: int = 0
    fps: float = 0.0


# ─── Unified Detector ────────────────────────────────────────────────────────


class ObjectDetector:
    """
    Unified YOLO-based object detector.

    Runs a single YOLOv8 inference pass and routes results to per-class
    post-processing. Much more efficient than running separate models.

    Usage:
        detector = ObjectDetector()
        detections, metrics = detector.detect(frame)
        annotated = detector.draw(frame, detections)
    """

    def __init__(self, config: Optional[ObjectDetectorConfig] = None) -> None:
        self._cfg = config or ObjectDetectorConfig()
        self._model: Optional[YOLO] = None  # type: ignore[assignment]
        self._frame_count: int = 0
        self._fps_history: List[float] = []

        if YOLO is not None:
            try:
                self._model = YOLO(self._cfg.model_path)
                if self._cfg.device != "cpu":
                    self._model.to(self._cfg.device)
                logger.info("object_detector_loaded",
                            model=self._cfg.model_path,
                            device=self._cfg.device,
                            classes=self._cfg.target_classes)
            except Exception:
                logger.exception("object_detector_load_failed")

    # ── Detection ─────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> Tuple[List[DetectedObject], DetectionMetrics]:
        """
        Run object detection on a BGR frame.

        Args:
            frame: Input image (H × W × 3, uint8, BGR).

        Returns:
            Tuple of (detections, metrics).
            Detections are sorted by distance (nearest first).
        """
        metrics = DetectionMetrics()

        if self._model is None:
            return [], metrics

        self._frame_count += 1
        h, w = frame.shape[:2]
        t_start = time.perf_counter()

        # ── YOLOv8 Inference ──────────────────────────────────────────────
        results = self._model(
            frame,
            verbose=False,
            conf=self._cfg.confidence_threshold,
            iou=self._cfg.nms_iou,
            imgsz=self._cfg.imgsz,
            half=self._cfg.half_precision and self._cfg.device != "cpu",
            classes=self._cfg.target_classes,
        )[0]

        t_infer = time.perf_counter()
        metrics.inference_time_ms = (t_infer - t_start) * 1000

        # ── Post-Processing ───────────────────────────────────────────────
        detections: List[DetectedObject] = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            bbox_area = (x2 - x1) * (y2 - y1)
            if bbox_area < self._cfg.min_bbox_area:
                continue

            # Resolve class
            class_entry = COCO_CLASSES.get(cls_id)
            if class_entry is None:
                continue

            coco_name, obj_class = class_entry
            bbox_height = y2 - y1

            # Distance estimation with per-class calibration
            ref_height = DISTANCE_CALIBRATION.get(cls_id, 150.0)
            distance = self._estimate_distance(bbox_height, ref_height)

            det = DetectedObject(
                object_class=obj_class,
                bbox=BoundingBox(x_min=x1, y_min=y1, x_max=x2, y_max=y2),
                confidence=conf,
                distance=distance,
            )
            detections.append(det)

        t_post = time.perf_counter()
        metrics.postprocess_time_ms = (t_post - t_infer) * 1000
        metrics.total_time_ms = (t_post - t_start) * 1000
        metrics.fps = 1000.0 / metrics.total_time_ms if metrics.total_time_ms > 0 else 0.0
        metrics.num_detections = len(detections)
        metrics.num_pedestrians = sum(1 for d in detections if d.object_class == ObjectClass.PEDESTRIAN)
        metrics.num_vehicles = sum(1 for d in detections if d.object_class == ObjectClass.VEHICLE)
        metrics.num_signs = sum(1 for d in detections if d.object_class == ObjectClass.TRAFFIC_SIGN)

        # Sort by distance
        detections.sort(key=lambda d: d.distance)

        return detections, metrics

    def detect_simple(self, frame: np.ndarray) -> List[DetectedObject]:
        """Simplified detection — returns only the detection list."""
        dets, _ = self.detect(frame)
        return dets

    # ── Visualization ─────────────────────────────────────────────────────

    def draw(self, frame: np.ndarray, detections: List[DetectedObject]) -> np.ndarray:
        """
        Draw bounding boxes, labels, and distance on a frame.

        Args:
            frame: Original BGR image.
            detections: List of DetectedObject to draw.

        Returns:
            Annotated copy of the frame.
        """
        display = frame.copy()

        for det in detections:
            color = CLASS_COLORS.get(det.object_class, (128, 128, 128))
            bbox = det.bbox
            x1, y1, x2, y2 = int(bbox.x_min), int(bbox.y_min), int(bbox.x_max), int(bbox.y_max)

            # Bounding box
            cv2.rectangle(display, (x1, y1), (x2, y2), color, self._cfg.bbox_thickness)

            # Label construction
            label_parts = [det.object_class.name.lower()]
            if self._cfg.show_confidence:
                label_parts.append(f"{det.confidence:.0%}")
            if self._cfg.show_distance:
                label_parts.append(f"{det.distance:.1f}m")
            if det.sign_type and det.sign_type != SignType.UNKNOWN:
                label_parts = [det.sign_type.name] + label_parts[1:]

            label = " | ".join(label_parts)

            # Label background
            (label_w, label_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, self._cfg.font_scale, 1
            )
            cv2.rectangle(display, (x1, y1 - label_h - baseline - 4), (x1 + label_w + 4, y1), color, -1)
            cv2.putText(
                display, label, (x1 + 2, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX, self._cfg.font_scale, (255, 255, 255), 1, cv2.LINE_AA,
            )

            # Danger indicator for close pedestrians
            if det.object_class == ObjectClass.PEDESTRIAN and det.distance < 10:
                thickness = 3 if det.distance < 5 else 2
                cv2.rectangle(display, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (0, 0, 255), thickness)

        return display

    def draw_with_hud(
        self,
        frame: np.ndarray,
        detections: List[DetectedObject],
        metrics: DetectionMetrics,
    ) -> np.ndarray:
        """Draw detections + performance HUD overlay."""
        display = self.draw(frame, detections)
        h, w = display.shape[:2]

        # HUD background
        hud_h = 95
        overlay = display.copy()
        cv2.rectangle(overlay, (w - 290, 0), (w, hud_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, display, 0.4, 0, display)

        font = cv2.FONT_HERSHEY_SIMPLEX
        white = (255, 255, 255)
        green = (0, 255, 0)

        texts = [
            (f"FPS: {metrics.fps:.0f}", green),
            (f"Inference: {metrics.inference_time_ms:.1f} ms", white),
            (f"Objects: {metrics.num_detections}", white),
            (f"P:{metrics.num_pedestrians}  V:{metrics.num_vehicles}  S:{metrics.num_signs}", white),
        ]

        for i, (text, color) in enumerate(texts):
            y = 20 + i * 20
            cv2.putText(display, text, (w - 280, y), font, 0.5, color, 1, cv2.LINE_AA)

        return display

    # ── Utilities ─────────────────────────────────────────────────────────

    def _estimate_distance(self, bbox_height_px: float, ref_height: float) -> float:
        """Calibrated monocular distance estimation."""
        if bbox_height_px <= 0:
            return 150.0
        estimated = (ref_height * self._cfg.reference_distance_m) / bbox_height_px
        return max(0.5, min(estimated, 300.0))

    def filter_by_class(
        self, detections: List[DetectedObject], obj_class: ObjectClass
    ) -> List[DetectedObject]:
        """Filter detections by object class."""
        return [d for d in detections if d.object_class == obj_class]

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def config(self) -> ObjectDetectorConfig:
        return self._cfg
