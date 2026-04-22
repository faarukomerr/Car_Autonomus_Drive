"""
antigravity.perception.sign_recognizer — Traffic sign detection + classification.

Two-stage pipeline:
    Stage 1 — YOLO detection: Detect traffic-sign-shaped objects in the frame.
              Uses a general YOLO model filtering for relevant COCO classes
              (stop sign, traffic light) plus custom-trained sign detection.
    Stage 2 — CNN classification: Crop each detected sign and classify using
              MobileNetV2 fine-tuned on the GTSRB (German Traffic Sign
              Recognition Benchmark) dataset.

Features:
    - Two-stage detect → classify architecture for accuracy
    - GTSRB classification (43 classes) with readable labels
    - Graceful fallback when models are unavailable
    - Speed limit extraction for the planning layer
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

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
    import torch
    import torchvision.transforms as T
    from torchvision.models import mobilenet_v2
except ImportError:
    torch = None  # type: ignore[assignment]

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None  # type: ignore[assignment, misc]


# ─── GTSRB Label Mapping ─────────────────────────────────────────────────────

GTSRB_LABELS: Dict[int, str] = {
    0: "Speed 20",    1: "Speed 30",    2: "Speed 50",
    3: "Speed 60",    4: "Speed 70",    5: "Speed 80",
    6: "End 80",      7: "Speed 100",   8: "Speed 120",
    9: "No Passing",  10: "No Passing >3.5t",
    11: "Priority at Intersection",     12: "Priority Road",
    13: "Yield",      14: "Stop",       15: "No Vehicles",
    16: "No >3.5t",   17: "No Entry",   18: "General Danger",
    19: "Curve Left",  20: "Curve Right",
    21: "Double Curve", 22: "Bumpy Road", 23: "Slippery Road",
    24: "Road Narrows Right", 25: "Road Work",
    26: "Traffic Signals", 27: "Pedestrians", 28: "Children Crossing",
    29: "Bicycles",   30: "Beware Ice/Snow",
    31: "Wild Animals", 32: "End Restrictions",
    33: "Turn Right Ahead", 34: "Turn Left Ahead",
    35: "Ahead Only", 36: "Go Straight or Right",
    37: "Go Straight or Left", 38: "Keep Right",
    39: "Keep Left",  40: "Roundabout Mandatory",
    41: "End No Passing", 42: "End No Passing >3.5t",
}

# Map GTSRB class ID → SignType enum
GTSRB_TO_SIGN_TYPE: Dict[int, SignType] = {
    1: SignType.SPEED_30,
    2: SignType.SPEED_50,
    3: SignType.SPEED_60,
    4: SignType.SPEED_70,
    5: SignType.SPEED_80,
    12: SignType.PRIORITY,
    13: SignType.YIELD,
    14: SignType.STOP,
    17: SignType.NO_ENTRY,
}

# Map speed sign class IDs → speed limit in km/h
SPEED_LIMIT_MAP: Dict[int, int] = {
    0: 20,  1: 30,  2: 50,  3: 60,
    4: 70,  5: 80,  7: 100, 8: 120,
}


# ─── Configuration ────────────────────────────────────────────────────────────


@dataclass
class SignRecognizerConfig:
    """Configuration for traffic sign recognition."""
    # Stage 1: YOLO detection
    yolo_model_path: str = "yolov8n.pt"
    yolo_confidence: float = 0.35
    yolo_device: str = "cpu"
    yolo_imgsz: int = 640
    # COCO classes that might be signs (11=stop sign, 9=traffic light)
    yolo_sign_classes: Tuple[int, ...] = (9, 11)
    # Stage 2: MobileNetV2 classification
    classifier_model_path: Optional[str] = None  # path to fine-tuned weights
    classifier_input_size: int = 48
    classifier_num_classes: int = 43
    classifier_device: str = "cpu"
    # Min crop size to attempt classification
    min_crop_size: int = 20
    # Distance estimation
    reference_height_px: float = 80.0
    reference_distance_m: float = 10.0


# ─── Recognizer ───────────────────────────────────────────────────────────────


class SignRecognizer:
    """
    Two-stage traffic sign detection + classification.

    Usage:
        recognizer = SignRecognizer()
        detections = recognizer.detect(frame)        # List[DetectedObject]
        speed = recognizer.extract_speed_limit(dets)  # Optional[int]
    """

    def __init__(self, config: Optional[SignRecognizerConfig] = None, **kwargs) -> None:
        self._cfg = config or SignRecognizerConfig(**{
            k: v for k, v in kwargs.items() if hasattr(SignRecognizerConfig, k)
        })
        self._yolo: Optional[YOLO] = None  # type: ignore[assignment]
        self._classifier = None
        self._transform = None

        # Load YOLO detector (Stage 1)
        if YOLO is not None:
            try:
                self._yolo = YOLO(self._cfg.yolo_model_path)
                if self._cfg.yolo_device != "cpu":
                    self._yolo.to(self._cfg.yolo_device)
                logger.info("sign_yolo_loaded", model=self._cfg.yolo_model_path)
            except Exception:
                logger.exception("sign_yolo_load_failed")

        # Load classifier (Stage 2)
        if torch is not None:
            self._transform = T.Compose([
                T.ToPILImage(),
                T.Resize((self._cfg.classifier_input_size, self._cfg.classifier_input_size)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            self._classifier = mobilenet_v2(num_classes=self._cfg.classifier_num_classes)

            if self._cfg.classifier_model_path:
                try:
                    state = torch.load(
                        self._cfg.classifier_model_path,
                        map_location=self._cfg.classifier_device,
                        weights_only=True,
                    )
                    self._classifier.load_state_dict(state)
                    logger.info("sign_classifier_loaded", path=self._cfg.classifier_model_path)
                except FileNotFoundError:
                    logger.warning("sign_classifier_not_found",
                                   path=self._cfg.classifier_model_path,
                                   msg="Using untrained classifier — predictions will be random")

            self._classifier.to(self._cfg.classifier_device)
            self._classifier.eval()

    def detect(self, frame: np.ndarray) -> List[DetectedObject]:
        """
        Detect and classify traffic signs in a BGR frame.

        Returns:
            List of DetectedObject with class=TRAFFIC_SIGN and sign_type set.
        """
        if self._yolo is None:
            return []

        h, w = frame.shape[:2]

        # Stage 1: Detect sign-like objects
        results = self._yolo(
            frame,
            verbose=False,
            conf=self._cfg.yolo_confidence,
            imgsz=self._cfg.yolo_imgsz,
            classes=list(self._cfg.yolo_sign_classes),
        )[0]

        detections: List[DetectedObject] = []

        for box in results.boxes:
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            crop_w, crop_h = int(x2 - x1), int(y2 - y1)

            if crop_w < self._cfg.min_crop_size or crop_h < self._cfg.min_crop_size:
                continue

            # Stage 2: Classify the cropped sign
            sign_type = SignType.UNKNOWN
            classify_conf = conf

            if self._classifier is not None and self._transform is not None:
                crop = frame[int(y1):int(y2), int(x1):int(x2)]
                if crop.size > 0:
                    sign_type, classify_conf = self._classify_crop(crop)

            distance = self._estimate_distance(crop_h)

            detections.append(DetectedObject(
                object_class=ObjectClass.TRAFFIC_SIGN,
                bbox=BoundingBox(x_min=x1, y_min=y1, x_max=x2, y_max=y2),
                confidence=classify_conf,
                distance=distance,
                sign_type=sign_type,
            ))

        if detections:
            logger.debug("signs_detected", count=len(detections))

        return detections

    def classify(self, crop: np.ndarray) -> Tuple[SignType, float]:
        """
        Classify a cropped sign image (public API for standalone use).

        Args:
            crop: BGR image of the sign region.

        Returns:
            (SignType, confidence) tuple.
        """
        return self._classify_crop(crop)

    def _classify_crop(self, crop: np.ndarray) -> Tuple[SignType, float]:
        """Internal classification of a cropped sign."""
        if self._classifier is None or torch is None or self._transform is None:
            return SignType.UNKNOWN, 0.0

        rgb = crop[:, :, ::-1].copy()  # BGR → RGB
        tensor = self._transform(rgb).unsqueeze(0).to(self._cfg.classifier_device)

        with torch.no_grad():
            output = self._classifier(tensor)
            probs = torch.softmax(output, dim=1)
            confidence, class_idx = torch.max(probs, dim=1)

        gtsrb_id = class_idx.item()
        sign_type = GTSRB_TO_SIGN_TYPE.get(gtsrb_id, SignType.UNKNOWN)
        return sign_type, confidence.item()

    def _estimate_distance(self, bbox_height_px: int) -> float:
        """Estimate distance to a traffic sign."""
        if bbox_height_px <= 0:
            return 100.0
        estimated = (self._cfg.reference_height_px * self._cfg.reference_distance_m) / bbox_height_px
        return max(1.0, min(estimated, 200.0))

    @staticmethod
    def extract_speed_limit(detections: List[DetectedObject]) -> Optional[int]:
        """
        Extract the speed limit from detected signs.

        Returns:
            Speed limit in km/h, or None if no speed sign detected.
        """
        for det in detections:
            if det.sign_type is None:
                continue
            # Map SignType back to speed
            speed_map = {
                SignType.SPEED_30: 30, SignType.SPEED_50: 50,
                SignType.SPEED_60: 60, SignType.SPEED_70: 70,
                SignType.SPEED_80: 80,
            }
            if det.sign_type in speed_map:
                return speed_map[det.sign_type]
        return None

    @staticmethod
    def get_sign_label(sign_type: SignType) -> str:
        """Get a human-readable label for a sign type."""
        labels = {
            SignType.SPEED_30: "Speed 30", SignType.SPEED_50: "Speed 50",
            SignType.SPEED_60: "Speed 60", SignType.SPEED_70: "Speed 70",
            SignType.SPEED_80: "Speed 80", SignType.STOP: "STOP",
            SignType.YIELD: "Yield", SignType.NO_ENTRY: "No Entry",
            SignType.PRIORITY: "Priority", SignType.UNKNOWN: "Unknown",
        }
        return labels.get(sign_type, "Unknown")

    @property
    def is_loaded(self) -> bool:
        return self._yolo is not None
