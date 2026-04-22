"""
antigravity.common.math_utils — Mathematical helper functions.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def normalize_angle(angle: float) -> float:
    """Normalize an angle to [-π, π]."""
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Euclidean distance between two 2D points."""
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def world_to_vehicle(
    world_x: float,
    world_y: float,
    ego_x: float,
    ego_y: float,
    ego_yaw: float,
) -> Tuple[float, float]:
    """Transform a world-frame point into the vehicle (ego) frame."""
    dx = world_x - ego_x
    dy = world_y - ego_y
    cos_yaw = math.cos(-ego_yaw)
    sin_yaw = math.sin(-ego_yaw)
    local_x = dx * cos_yaw - dy * sin_yaw
    local_y = dx * sin_yaw + dy * cos_yaw
    return local_x, local_y


def compute_curvature(coefficients: np.ndarray, y_eval: float = 0.0) -> float:
    """
    Compute the curvature of a 2nd-order polynomial at a given y value.

    coefficients: [a, b, c] for f(y) = a*y^2 + b*y + c
    """
    a, b, _ = coefficients
    numerator = abs(2 * a)
    denominator = (1 + (2 * a * y_eval + b) ** 2) ** 1.5
    return numerator / denominator if denominator != 0 else 0.0


def moving_average(values: np.ndarray, window: int = 5) -> np.ndarray:
    """Apply a simple moving average filter."""
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp a value between min and max."""
    return max(min_val, min(max_val, value))
