"""
antigravity.perception.db_perception — Database-Driven Perception Layer

Connects to the PostgreSQL environment database to query:
- Active lane and road curvature
- Nearest traffic signs (speed limits, stop signs, traffic lights)
- Dynamic obstacles (vehicles, pedestrians)

Replaces YOLO and OpenCV for the Web Simulation pivot.
"""

from __future__ import annotations

import math
from typing import List, Optional

import structlog
from sqlalchemy import create_engine, text

from antigravity.common.data_classes import (
    BoundingBox,
    DetectedObject,
    EgoState,
    LaneInfo,
    ObjectClass,
    SignType,
    WorldSnapshot,
)

logger = structlog.get_logger(__name__)


class DatabasePerception:
    """Queries the PostgreSQL simulation database to build a WorldSnapshot."""

    def __init__(self, db_uri: str) -> None:
        self.engine = create_engine(db_uri)
        logger.info("db_perception_initialized", uri=db_uri.replace(db_uri.split('@')[0], '***'))

    def _distance(self, x1: float, y1: float, x2: float, y2: float) -> float:
        return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

    def perceive(self, ego: EgoState, timestamp: float) -> WorldSnapshot:
        """Query the database relative to the ego vehicle's position."""
        
        objects = []
        traffic_light = None
        speed_limit = 50.0
        lane_detected = False
        center_offset = 0.0
        curvature = 0.0

        with self.engine.connect() as conn:
            # 1. Query Road Network (HD Map)
            # Find the closest road segment to get speed limit and curvature
            query_road = text("""
                SELECT road_type, speed_limit, curvature,
                       start_x, start_y, end_x, end_y, lane_width
                FROM road_network
            """)
            result = conn.execute(query_road)
            min_road_dist = float('inf')
            
            for row in result:
                # Simple distance to line segment approximation
                rx = (row.start_x + row.end_x) / 2
                ry = (row.start_y + row.end_y) / 2
                dist = self._distance(ego.x, ego.y, rx, ry)
                
                if dist < min_road_dist and dist < 50.0:
                    min_road_dist = dist
                    speed_limit = float(row.speed_limit)
                    curvature = float(row.curvature)
                    lane_detected = True
                    # In a real HD map we'd project ego onto the spline.
                    # Here we just mock a small offset if we're close to a road.
                    center_offset = 0.0

            # 2. Query Traffic Signs (within 50m)
            query_signs = text("""
                SELECT sign_type, x, y, direction_rad, state
                FROM traffic_signs
            """)
            result = conn.execute(query_signs)
            for row in result:
                dist = self._distance(ego.x, ego.y, float(row.x), float(row.y))
                if dist < 50.0:
                    obj_class = ObjectClass.TRAFFIC_SIGN
                    stype = None
                    if row.sign_type == 'STOP':
                        stype = SignType.STOP
                    elif 'SPEED' in str(row.sign_type):
                        try:
                            # e.g., 'SPEED_30' -> 30
                            limit = int(str(row.sign_type).split('_')[1])
                            stype = getattr(SignType, f"SPEED_{limit}", SignType.UNKNOWN)
                        except:
                            stype = SignType.UNKNOWN
                    elif row.sign_type == 'TRAFFIC_LIGHT':
                        obj_class = ObjectClass.TRAFFIC_LIGHT
                        if dist < 30.0:
                            traffic_light = str(row.state)

                    objects.append(DetectedObject(
                        object_class=obj_class,
                        bbox=BoundingBox(0,0,10,10), # DB doesn't use pixel coords
                        confidence=1.0,              # Ground truth = 100% confidence
                        distance=dist,
                        sign_type=stype
                    ))

            # 3. Query Dynamic Objects (Vehicles/Pedestrians)
            query_dyn = text("""
                SELECT object_class, x, y, speed
                FROM dynamic_objects
                WHERE is_ego = FALSE
            """)
            result = conn.execute(query_dyn)
            for row in result:
                dist = self._distance(ego.x, ego.y, float(row.x), float(row.y))
                if dist < 100.0:
                    cls = ObjectClass.VEHICLE if row.object_class == 'VEHICLE' else ObjectClass.PEDESTRIAN
                    # Relative velocity = obstacle speed - ego speed (simplified parallel assume)
                    rel_vel = float(row.speed) - ego.speed
                    lat_dist = float(row.y) - ego.y
                    
                    objects.append(DetectedObject(
                        object_class=cls,
                        bbox=BoundingBox(0,0,10,10),
                        confidence=1.0,
                        distance=dist,
                        relative_velocity=rel_vel,
                        lateral_distance=lat_dist
                    ))

        return WorldSnapshot(
            timestamp=timestamp,
            ego=ego,
            objects=objects,
            speed_limit=speed_limit,
            traffic_light_state=traffic_light,
            lanes=LaneInfo(
                detected=lane_detected,
                center_offset=center_offset,
                curvature=curvature
            )
        )
