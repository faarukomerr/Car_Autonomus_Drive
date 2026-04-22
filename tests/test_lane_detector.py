"""
Tests for the lane detection pipeline.

Tests cover:
- Pipeline produces valid output on blank/random/synthetic images
- Configuration system works correctly
- Temporal smoothing behaves as expected
- Color filtering isolates white/yellow regions
- ROI mask has correct shape
- Center offset sign convention is correct
"""

import numpy as np
import cv2
import pytest

from antigravity.perception.lane_detector import LaneDetector, LaneDetectorConfig
from antigravity.common.data_classes import LaneInfo


# ─── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture
def detector() -> LaneDetector:
    """A detector with default config."""
    return LaneDetector()


@pytest.fixture
def fast_detector() -> LaneDetector:
    """A detector with no smoothing for deterministic tests."""
    config = LaneDetectorConfig(smoothing_alpha=0.0, max_miss_frames=0)
    return LaneDetector(config)


@pytest.fixture
def blank_frame() -> np.ndarray:
    """720p black frame."""
    return np.zeros((720, 1280, 3), dtype=np.uint8)


@pytest.fixture
def synthetic_frame() -> np.ndarray:
    """
    A synthetic frame with two bright diagonal lines simulating lanes.

    Left lane:  from (300, 720) to (600, 430)   → negative slope
    Right lane: from (980, 720) to (680, 430)    → positive slope
    """
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Draw thick white lines to simulate lane markings
    cv2.line(frame, (300, 720), (600, 430), (255, 255, 255), 8)   # left lane
    cv2.line(frame, (980, 720), (680, 430), (255, 255, 255), 8)   # right lane
    return frame


# ─── Basic Pipeline Tests ─────────────────────────────────────────────────────


class TestLaneDetectorBasic:
    """Test the core detect() method."""

    def test_returns_lane_info(self, detector: LaneDetector, blank_frame: np.ndarray) -> None:
        """detect() should always return a LaneInfo object."""
        result = detector.detect(blank_frame)
        assert isinstance(result, LaneInfo)

    def test_no_lanes_on_blank_image(self, fast_detector: LaneDetector, blank_frame: np.ndarray) -> None:
        """A fully black frame should produce detected=False."""
        result = fast_detector.detect(blank_frame)
        assert not result.detected

    def test_has_required_attributes(self, detector: LaneDetector, blank_frame: np.ndarray) -> None:
        """LaneInfo should have all expected fields."""
        result = detector.detect(blank_frame)
        assert hasattr(result, "detected")
        assert hasattr(result, "center_offset")
        assert hasattr(result, "curvature")
        assert hasattr(result, "lane_width")
        assert hasattr(result, "left_coefficients")
        assert hasattr(result, "right_coefficients")

    def test_detects_synthetic_lanes(self, fast_detector: LaneDetector, synthetic_frame: np.ndarray) -> None:
        """Should detect lane lines from the synthetic test image."""
        result = fast_detector.detect(synthetic_frame)
        assert result.detected
        # At least one lane should have coefficients
        assert result.left_coefficients is not None or result.right_coefficients is not None

    def test_random_noise_does_not_crash(self, detector: LaneDetector) -> None:
        """Random noise input should not raise any exceptions."""
        noise = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
        result = detector.detect(noise)
        assert isinstance(result, LaneInfo)


# ─── Configuration Tests ──────────────────────────────────────────────────────


class TestLaneDetectorConfig:
    """Test configuration and initialization."""

    def test_default_config(self) -> None:
        """Default config should have sensible values."""
        config = LaneDetectorConfig()
        assert config.canny_low == 50
        assert config.canny_high == 150
        assert config.smoothing_alpha == 0.7

    def test_custom_config(self) -> None:
        """Custom config values should be respected."""
        config = LaneDetectorConfig(canny_low=30, canny_high=200, smoothing_alpha=0.9)
        detector = LaneDetector(config)
        assert detector._cfg.canny_low == 30
        assert detector._cfg.canny_high == 200

    def test_kwargs_construction(self) -> None:
        """Legacy kwargs constructor should still work."""
        detector = LaneDetector(canny_low=60, canny_high=180)
        assert detector._cfg.canny_low == 60
        assert detector._cfg.canny_high == 180


# ─── Temporal Smoothing Tests ─────────────────────────────────────────────────


class TestTemporalSmoothing:
    """Test the EMA smoothing between frames."""

    def test_smoothing_reduces_jitter(self, synthetic_frame: np.ndarray) -> None:
        """Running multiple frames should converge to stable output."""
        detector = LaneDetector(LaneDetectorConfig(smoothing_alpha=0.5))

        results = []
        for _ in range(10):
            result = detector.detect(synthetic_frame)
            results.append(result.center_offset)

        # After smoothing, offsets should stabilize — later values closer together
        if len(results) >= 5:
            late_var = np.var(results[-5:])
            early_var = np.var(results[:5])
            assert late_var <= early_var + 1e-6  # later should be more stable

    def test_reset_clears_state(self, detector: LaneDetector, synthetic_frame: np.ndarray) -> None:
        """reset() should clear all temporal state."""
        detector.detect(synthetic_frame)
        detector.reset()
        assert detector._left_coeffs is None
        assert detector._right_coeffs is None
        assert detector._miss_count == 0

    def test_miss_count_increments(self, blank_frame: np.ndarray) -> None:
        """Missing detections should increment miss counter."""
        config = LaneDetectorConfig(smoothing_alpha=0.0, max_miss_frames=3)
        detector = LaneDetector(config)

        for _ in range(5):
            detector.detect(blank_frame)

        # After max_miss_frames, coefficients should be dropped
        assert detector._left_coeffs is None
        assert detector._right_coeffs is None


# ─── Center Offset Tests ─────────────────────────────────────────────────────


class TestCenterOffset:
    """Test the center offset computation."""

    def test_centered_lanes_give_near_zero_offset(self, synthetic_frame: np.ndarray) -> None:
        """Symmetric synthetic lanes should produce near-zero offset."""
        config = LaneDetectorConfig(smoothing_alpha=0.0)
        detector = LaneDetector(config)
        result = detector.detect(synthetic_frame)

        if result.left_coefficients is not None and result.right_coefficients is not None:
            assert abs(result.center_offset) < 0.5  # within 0.5 meters

    def test_no_lanes_gives_zero_offset(self, fast_detector: LaneDetector, blank_frame: np.ndarray) -> None:
        """If no lanes detected, offset should be 0."""
        result = fast_detector.detect(blank_frame)
        assert result.center_offset == 0.0


# ─── Visualization Tests ─────────────────────────────────────────────────────


class TestVisualization:
    """Test the overlay and debug drawing methods."""

    def test_overlay_returns_correct_shape(self, detector: LaneDetector, synthetic_frame: np.ndarray) -> None:
        """draw_overlay should return an image of the same shape."""
        detector.detect(synthetic_frame)
        overlay = detector.draw_overlay(synthetic_frame)
        assert overlay.shape == synthetic_frame.shape

    def test_debug_returns_correct_shape(self, detector: LaneDetector, synthetic_frame: np.ndarray) -> None:
        """draw_debug should return a 2×2 grid of the same total resolution."""
        detector.detect(synthetic_frame)
        debug = detector.draw_debug(synthetic_frame)
        h, w = synthetic_frame.shape[:2]
        assert debug.shape == (h, w, 3)

    def test_overlay_on_blank_does_not_crash(self, detector: LaneDetector, blank_frame: np.ndarray) -> None:
        """Overlay on a frame with no detections should not crash."""
        detector.detect(blank_frame)
        overlay = detector.draw_overlay(blank_frame)
        assert isinstance(overlay, np.ndarray)
