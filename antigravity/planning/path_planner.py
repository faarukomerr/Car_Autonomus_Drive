"""
antigravity.planning.path_planner — Trajectory generation via cubic spline interpolation.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from scipy.interpolate import CubicSpline
import structlog

from antigravity.common.data_classes import TrajectoryPoint
from antigravity.common.math_utils import normalize_angle

logger = structlog.get_logger(__name__)


class PathPlanner:
    """
    Generates smooth, drivable trajectories from a sequence of waypoints.
    """

    def __init__(self, spacing: float = 1.0, lookahead: int = 50) -> None:
        """
        Args:
            spacing: Distance between trajectory points (meters).
            lookahead: Number of trajectory points to generate.
        """
        self._spacing = spacing
        self._lookahead = lookahead

    def plan(
        self,
        waypoints: List[Tuple[float, float]],
        target_speed: float,
    ) -> List[TrajectoryPoint]:
        """
        Generate a smooth trajectory through the given waypoints.

        Args:
            waypoints: List of (x, y) waypoints from the map.
            target_speed: Desired speed along the trajectory (m/s).

        Returns:
            List of TrajectoryPoints.
        """
        if len(waypoints) < 2:
            return []

        pts = np.array(waypoints)
        x, y = pts[:, 0], pts[:, 1]

        # Parameterize by cumulative distance
        distances = np.zeros(len(x))
        for i in range(1, len(x)):
            distances[i] = distances[i - 1] + np.sqrt((x[i] - x[i - 1]) ** 2 + (y[i] - y[i - 1]) ** 2)

        if distances[-1] < 1e-6:
            return []

        # Cubic spline interpolation
        cs_x = CubicSpline(distances, x)
        cs_y = CubicSpline(distances, y)

        # Sample at regular spacing
        total_distance = min(distances[-1], self._lookahead * self._spacing)
        sample_distances = np.arange(0, total_distance, self._spacing)

        trajectory: List[TrajectoryPoint] = []

        for s in sample_distances:
            px = float(cs_x(s))
            py = float(cs_y(s))
            dx = float(cs_x(s, 1))  # first derivative
            dy = float(cs_y(s, 1))
            heading = normalize_angle(np.arctan2(dy, dx))

            # Curvature from second derivative
            ddx = float(cs_x(s, 2))
            ddy = float(cs_y(s, 2))
            denom = (dx ** 2 + dy ** 2) ** 1.5
            curvature = abs(dx * ddy - dy * ddx) / denom if denom > 1e-6 else 0.0

            # Reduce speed in curves
            speed = target_speed
            if curvature > 0.01:
                speed = min(target_speed, np.sqrt(3.0 / curvature))  # lateral accel limit ~3 m/s²

            trajectory.append(TrajectoryPoint(
                x=px,
                y=py,
                target_speed=speed,
                heading=heading,
                curvature=curvature,
            ))

        return trajectory
