"""
antigravity.perception.lane_detector — Production lane detection using classical CV.

┌─────────────────────────────────────────────────────────────────────────────┐
│  PIPELINE (per frame):                                                      │
│                                                                             │
│  1. Color Filtering  — Convert to HLS, threshold the white & yellow lanes   │
│  2. Grayscale        — Merge color mask with luminance channel              │
│  3. Gaussian Blur    — Remove high-frequency noise (5×5 kernel)             │
│  4. Canny Edges      — Detect gradient discontinuities (double threshold)   │
│  5. ROI Masking      — Keep only the trapezoidal road region                │
│  6. Hough Transform  — Extract straight line segments from edge map         │
│  7. Slope Filtering  — Split lines into left/right by slope sign & range    │
│  8. Polynomial Fit   — Fit 2nd-order curves to left & right point clouds    │
│  9. Temporal Smooth  — Exponential moving average across frames             │
│ 10. Metrics          — Compute center offset, curvature, lane width         │
└─────────────────────────────────────────────────────────────────────────────┘

Features:
    - HLS color-space filtering for robust white/yellow lane extraction
    - Trapezoidal ROI with configurable vertices
    - Temporal smoothing (EMA) to suppress per-frame jitter
    - Full debug visualization with lane overlay, ROI, and HUD
    - Curvature and center-offset computation
    - Graceful fallback when lanes are temporarily lost
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
import structlog

from antigravity.common.data_classes import LaneInfo

logger = structlog.get_logger(__name__)


# ─── Configuration ────────────────────────────────────────────────────────────


@dataclass
class LaneDetectorConfig:
    """All tunable parameters for the lane detection pipeline."""

    # Canny edge detection thresholds
    canny_low: int = 50
    canny_high: int = 150

    # Gaussian blur kernel size (must be odd)
    blur_kernel: int = 5

    # HLS color thresholds for white lanes
    white_hls_low: Tuple[int, int, int] = (0, 200, 0)
    white_hls_high: Tuple[int, int, int] = (255, 255, 255)

    # HLS color thresholds for yellow lanes
    yellow_hls_low: Tuple[int, int, int] = (10, 50, 100)
    yellow_hls_high: Tuple[int, int, int] = (40, 255, 255)

    # Hough transform parameters
    hough_rho: float = 2.0
    hough_theta_deg: float = 1.0
    hough_threshold: int = 30
    hough_min_line_length: int = 40
    hough_max_line_gap: int = 150

    # Slope filtering — reject lines outside this absolute slope range
    min_slope: float = 0.3
    max_slope: float = 3.0

    # ROI trapezoid ratios (fraction of image width/height)
    roi_bottom_left_x: float = 0.05
    roi_bottom_right_x: float = 0.95
    roi_top_left_x: float = 0.42
    roi_top_right_x: float = 0.58
    roi_top_y: float = 0.60      # how far up the ROI extends (0 = top)

    # Polynomial degree for lane fitting
    poly_degree: int = 2

    # Temporal smoothing factor (0 = no smoothing, 1 = full memory)
    smoothing_alpha: float = 0.7

    # Maximum number of frames to keep the last known lane when detection fails
    max_miss_frames: int = 8

    # Pixel-to-meter conversion factor (approximate for a typical dashcam)
    pixels_to_meters: float = 0.003

    # Debug visualization
    overlay_color_left: Tuple[int, int, int] = (255, 100, 100)   # BGR blue-ish
    overlay_color_right: Tuple[int, int, int] = (100, 100, 255)  # BGR red-ish
    overlay_fill_color: Tuple[int, int, int] = (0, 180, 80)      # BGR green
    overlay_thickness: int = 3
    overlay_fill_alpha: float = 0.25


# ─── Lane Detector ────────────────────────────────────────────────────────────


class LaneDetector:
    """
    Detects lane lines from front-camera BGR images.

    Usage:
        detector = LaneDetector()               # or LaneDetector(LaneDetectorConfig(...))
        lane_info = detector.detect(frame)       # returns LaneInfo dataclass
        debug_img = detector.draw_overlay(frame) # returns annotated frame
    """

    def __init__(self, config: Optional[LaneDetectorConfig] = None, **kwargs) -> None:
        """
        Initialize the lane detector.

        Args:
            config: A LaneDetectorConfig object. If None, uses defaults.
            **kwargs: Override individual config fields (e.g., canny_low=60).
                      These are applied on top of the config object.
        """
        if config is not None:
            self._cfg = config
        else:
            # Support legacy keyword-argument construction from the old API
            self._cfg = LaneDetectorConfig(**{
                k: v for k, v in kwargs.items()
                if hasattr(LaneDetectorConfig, k)
            })

        # Temporal state
        self._left_coeffs: Optional[np.ndarray] = None
        self._right_coeffs: Optional[np.ndarray] = None
        self._miss_count: int = 0

        # Cache the last full LaneInfo for the overlay method
        self._last_lane_info: LaneInfo = LaneInfo()

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> LaneInfo:
        """
        Run the full lane detection pipeline on a single BGR frame.

        Args:
            frame: Input image as a NumPy array (H × W × 3, uint8, BGR).

        Returns:
            LaneInfo with polynomial coefficients, offsets, and curvature.
        """
        h, w = frame.shape[:2]

        # ── Step 1: Color filtering ───────────────────────────────────────────
        color_mask = self._color_filter(frame)

        # ── Step 2-3: Grayscale + blur ────────────────────────────────────────
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        combined = cv2.bitwise_or(gray, color_mask)
        blurred = cv2.GaussianBlur(combined, (self._cfg.blur_kernel, self._cfg.blur_kernel), 0)

        # ── Step 4: Canny edge detection ──────────────────────────────────────
        edges = cv2.Canny(blurred, self._cfg.canny_low, self._cfg.canny_high)

        # ── Step 5: Region of interest ────────────────────────────────────────
        roi_mask = self._make_roi_mask(edges.shape, w, h)
        masked_edges = cv2.bitwise_and(edges, roi_mask)

        # ── Step 6: Hough line transform ──────────────────────────────────────
        lines = cv2.HoughLinesP(
            masked_edges,
            rho=self._cfg.hough_rho,
            theta=np.deg2rad(self._cfg.hough_theta_deg),
            threshold=self._cfg.hough_threshold,
            minLineLength=self._cfg.hough_min_line_length,
            maxLineGap=self._cfg.hough_max_line_gap,
        )

        # ── Step 7-8: Slope filter → polynomial fit ──────────────────────────
        left_pts, right_pts = self._classify_lines(lines, w)
        raw_left = self._fit_polynomial(left_pts)
        raw_right = self._fit_polynomial(right_pts)

        # ── Step 9: Temporal smoothing ────────────────────────────────────────
        detected = raw_left is not None or raw_right is not None

        if detected:
            self._miss_count = 0
            self._left_coeffs = self._smooth(self._left_coeffs, raw_left)
            self._right_coeffs = self._smooth(self._right_coeffs, raw_right)
        else:
            self._miss_count += 1
            if self._miss_count > self._cfg.max_miss_frames:
                self._left_coeffs = None
                self._right_coeffs = None

        # ── Step 10: Compute metrics ──────────────────────────────────────────
        center_offset = self._compute_center_offset(self._left_coeffs, self._right_coeffs, w, h)
        curvature = self._compute_curvature(self._left_coeffs, self._right_coeffs, h)
        lane_width = self._compute_lane_width(self._left_coeffs, self._right_coeffs, h)

        lane_info = LaneInfo(
            left_coefficients=self._left_coeffs,
            right_coefficients=self._right_coeffs,
            center_offset=center_offset,
            curvature=curvature,
            lane_width=lane_width,
            detected=self._left_coeffs is not None or self._right_coeffs is not None,
        )

        self._last_lane_info = lane_info
        return lane_info

    def draw_overlay(self, frame: np.ndarray, lane_info: Optional[LaneInfo] = None) -> np.ndarray:
        """
        Draw lane detection visualization on a frame.

        Args:
            frame: Original BGR frame.
            lane_info: LaneInfo to visualize (defaults to last detection).

        Returns:
            A copy of the frame with lane overlays and HUD.
        """
        info = lane_info or self._last_lane_info
        display = frame.copy()
        h, w = display.shape[:2]

        left_c = info.left_coefficients
        right_c = info.right_coefficients

        y_range = np.linspace(int(h * self._cfg.roi_top_y), h - 1, 80).astype(int)

        # Draw individual lane lines
        if left_c is not None:
            left_x = np.polyval(left_c, y_range).astype(int)
            pts_left = np.column_stack((left_x, y_range))
            cv2.polylines(display, [pts_left], False, self._cfg.overlay_color_left, self._cfg.overlay_thickness)

        if right_c is not None:
            right_x = np.polyval(right_c, y_range).astype(int)
            pts_right = np.column_stack((right_x, y_range))
            cv2.polylines(display, [pts_right], False, self._cfg.overlay_color_right, self._cfg.overlay_thickness)

        # Draw filled lane polygon
        if left_c is not None and right_c is not None:
            left_x = np.polyval(left_c, y_range).astype(int)
            right_x = np.polyval(right_c, y_range).astype(int)
            pts_left = np.column_stack((left_x, y_range))
            pts_right = np.column_stack((right_x, y_range))[::-1]
            polygon = np.vstack((pts_left, pts_right))

            overlay = display.copy()
            cv2.fillPoly(overlay, [polygon], self._cfg.overlay_fill_color)
            cv2.addWeighted(overlay, self._cfg.overlay_fill_alpha, display, 1 - self._cfg.overlay_fill_alpha, 0, display)

        # Draw ROI boundary
        roi_pts = self._get_roi_vertices(w, h)
        cv2.polylines(display, [roi_pts], True, (100, 100, 100), 1, cv2.LINE_AA)

        # HUD text
        self._draw_hud(display, info)

        return display

    def draw_debug(self, frame: np.ndarray) -> np.ndarray:
        """
        Build a multi-panel debug view showing each pipeline stage.

        Returns a 2×2 grid: [Original | Color Mask | Edges | Result]
        """
        h, w = frame.shape[:2]
        panel_h, panel_w = h // 2, w // 2

        # Panel 1: Original with ROI
        p1 = cv2.resize(frame.copy(), (panel_w, panel_h))
        roi_pts = self._get_roi_vertices(panel_w, panel_h)
        cv2.polylines(p1, [roi_pts], True, (0, 255, 255), 1)
        cv2.putText(p1, "1. Original + ROI", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # Panel 2: Color mask
        color_mask = self._color_filter(frame)
        p2 = cv2.resize(cv2.cvtColor(color_mask, cv2.COLOR_GRAY2BGR), (panel_w, panel_h))
        cv2.putText(p2, "2. Color Filter (HLS)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # Panel 3: Canny edges with ROI
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        combined = cv2.bitwise_or(gray, color_mask)
        blurred = cv2.GaussianBlur(combined, (self._cfg.blur_kernel, self._cfg.blur_kernel), 0)
        edges = cv2.Canny(blurred, self._cfg.canny_low, self._cfg.canny_high)
        roi_mask = self._make_roi_mask(edges.shape, w, h)
        masked_edges = cv2.bitwise_and(edges, roi_mask)
        p3 = cv2.resize(cv2.cvtColor(masked_edges, cv2.COLOR_GRAY2BGR), (panel_w, panel_h))
        cv2.putText(p3, "3. Canny + ROI", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # Panel 4: Result overlay
        result = self.draw_overlay(frame)
        p4 = cv2.resize(result, (panel_w, panel_h))
        cv2.putText(p4, "4. Lane Overlay", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # Assemble grid
        top_row = np.hstack((p1, p2))
        bottom_row = np.hstack((p3, p4))
        grid = np.vstack((top_row, bottom_row))

        return grid

    def reset(self) -> None:
        """Reset temporal state (e.g., when changing scenes)."""
        self._left_coeffs = None
        self._right_coeffs = None
        self._miss_count = 0
        self._last_lane_info = LaneInfo()

    # ── Private Pipeline Steps ────────────────────────────────────────────────

    def _color_filter(self, frame: np.ndarray) -> np.ndarray:
        """
        Step 1: Extract white and yellow lane markings using HLS color space.

        HLS is more robust than RGB to lighting changes because the Lightness
        channel separates illumination from chrominance.
        """
        hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)

        # White lane mask — high Lightness, any Hue
        white_mask = cv2.inRange(hls, np.array(self._cfg.white_hls_low), np.array(self._cfg.white_hls_high))

        # Yellow lane mask — restricted Hue range + moderate saturation
        yellow_mask = cv2.inRange(hls, np.array(self._cfg.yellow_hls_low), np.array(self._cfg.yellow_hls_high))

        combined = cv2.bitwise_or(white_mask, yellow_mask)
        return combined

    def _make_roi_mask(self, shape: tuple, w: int, h: int) -> np.ndarray:
        """
        Step 5: Create a trapezoidal region-of-interest mask.

        The trapezoid narrows toward the horizon to focus on the road ahead
        while excluding sky, trees, and oncoming traffic barriers.
        """
        mask = np.zeros(shape, dtype=np.uint8)
        vertices = self._get_roi_vertices(w, h)
        cv2.fillPoly(mask, [vertices], 255)
        return mask

    def _get_roi_vertices(self, w: int, h: int) -> np.ndarray:
        """Compute the 4 ROI trapezoid vertices."""
        return np.array([
            [int(w * self._cfg.roi_bottom_left_x), h],
            [int(w * self._cfg.roi_top_left_x), int(h * self._cfg.roi_top_y)],
            [int(w * self._cfg.roi_top_right_x), int(h * self._cfg.roi_top_y)],
            [int(w * self._cfg.roi_bottom_right_x), h],
        ], dtype=np.int32)

    def _classify_lines(
        self, lines: Optional[np.ndarray], img_width: int
    ) -> Tuple[list, list]:
        """
        Step 7: Separate Hough lines into left and right lane candidates.

        Classification rules:
        - Left lane:  negative slope, located in left half of image
        - Right lane: positive slope, located in right half of image
        - Reject:     near-horizontal lines (|slope| < min_slope)
        - Reject:     near-vertical lines (|slope| > max_slope)
        """
        left_points: list = []
        right_points: list = []

        if lines is None:
            return left_points, right_points

        mid_x = img_width / 2

        for line in lines:
            x1, y1, x2, y2 = line[0]

            if x2 == x1:
                continue  # vertical line — skip

            slope = (y2 - y1) / (x2 - x1)
            abs_slope = abs(slope)

            # Reject slopes outside the valid range
            if abs_slope < self._cfg.min_slope or abs_slope > self._cfg.max_slope:
                continue

            center_x = (x1 + x2) / 2

            # In image coordinates, y increases downward:
            #   - Left lane has negative slope (goes from bottom-left to top-right)
            #   - Right lane has positive slope (goes from bottom-right to top-left)
            if slope < 0 and center_x < mid_x:
                left_points.extend([(x1, y1), (x2, y2)])
            elif slope > 0 and center_x > mid_x:
                right_points.extend([(x1, y1), (x2, y2)])

        return left_points, right_points

    def _fit_polynomial(self, points: list) -> Optional[np.ndarray]:
        """
        Step 8: Fit a polynomial curve to a set of (x, y) lane points.

        We fit x = f(y) rather than y = f(x) because lane lines are nearly
        vertical in the image — this avoids issues with multi-valued functions.
        """
        if len(points) < 6:  # need enough points for a robust fit
            return None

        pts = np.array(points)
        try:
            coeffs = np.polyfit(pts[:, 1], pts[:, 0], self._cfg.poly_degree)
            return coeffs
        except (np.linalg.LinAlgError, ValueError):
            return None

    def _smooth(self, prev: Optional[np.ndarray], current: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """
        Step 9: Exponential moving average between consecutive frames.

        smoothed = α × previous + (1 - α) × current

        This reduces jitter without introducing significant latency.
        """
        if current is None:
            return prev
        if prev is None:
            return current

        alpha = self._cfg.smoothing_alpha
        return alpha * prev + (1 - alpha) * current

    # ── Metrics ───────────────────────────────────────────────────────────────

    def _compute_center_offset(
        self,
        left_c: Optional[np.ndarray],
        right_c: Optional[np.ndarray],
        w: int,
        h: int,
    ) -> float:
        """
        Step 10a: How far the vehicle is from lane center (in meters).

        Positive = vehicle is right of center.
        Negative = vehicle is left of center.
        """
        if left_c is None or right_c is None:
            return 0.0

        y_eval = h  # evaluate at the bottom of the image (closest to vehicle)
        left_x = np.polyval(left_c, y_eval)
        right_x = np.polyval(right_c, y_eval)
        lane_center_px = (left_x + right_x) / 2.0
        vehicle_center_px = w / 2.0

        offset_px = vehicle_center_px - lane_center_px
        return float(offset_px * self._cfg.pixels_to_meters)

    def _compute_curvature(
        self,
        left_c: Optional[np.ndarray],
        right_c: Optional[np.ndarray],
        h: int,
    ) -> float:
        """
        Step 10b: Radius of curvature at the bottom of the image.

        For a polynomial x = ay² + by + c, curvature κ = |2a| / (1 + (2ay+b)²)^1.5
        We average left and right curvatures for stability.
        """
        curvatures = []

        for coeffs in [left_c, right_c]:
            if coeffs is None or len(coeffs) < 3:
                continue
            a, b, _ = coeffs
            y_eval = h
            numerator = abs(2 * a)
            denominator = (1 + (2 * a * y_eval + b) ** 2) ** 1.5
            if denominator > 1e-9:
                curvatures.append(numerator / denominator)

        return float(np.mean(curvatures)) if curvatures else 0.0

    def _compute_lane_width(
        self,
        left_c: Optional[np.ndarray],
        right_c: Optional[np.ndarray],
        h: int,
    ) -> float:
        """Step 10c: Estimated lane width in meters at the bottom of the frame."""
        if left_c is None or right_c is None:
            return 3.5  # default assumption

        y_eval = h
        left_x = np.polyval(left_c, y_eval)
        right_x = np.polyval(right_c, y_eval)
        width_px = abs(right_x - left_x)
        return float(width_px * self._cfg.pixels_to_meters)

    # ── HUD ───────────────────────────────────────────────────────────────────

    @staticmethod
    def _draw_hud(display: np.ndarray, info: LaneInfo) -> None:
        """Draw heads-up-display text on the overlay frame."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        color = (255, 255, 255) if info.detected else (0, 0, 255)

        status = "DETECTED" if info.detected else "LOST"
        texts = [
            f"Lane: {status}",
            f"Offset: {info.center_offset:+.3f} m",
            f"Curvature: {info.curvature:.6f}",
            f"Width: {info.lane_width:.2f} m",
        ]

        # Background bar
        cv2.rectangle(display, (0, 0), (300, 25 * len(texts) + 10), (0, 0, 0), -1)

        for i, text in enumerate(texts):
            y = 22 + i * 25
            cv2.putText(display, text, (10, y), font, 0.55, color, 1, cv2.LINE_AA)
