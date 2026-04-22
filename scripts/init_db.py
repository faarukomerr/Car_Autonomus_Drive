"""
scripts.init_db — Initialize the Antigravity ADAS simulation database.

Connects to PostgreSQL, drops existing tables, creates the schema,
and populates the database with a static HD map (roads, lanes, signs)
and dynamic objects (NPC vehicles).

Usage:
    python scripts/init_db.py --uri postgresql://postgres:2003@localhost:5432/antigravity_sim
"""

import argparse
import sys
from datetime import datetime

import structlog
from sqlalchemy import (
    Column, Float, Integer, String, Boolean, DateTime,
    create_engine, MetaData, Table, inspect, text
)

logger = structlog.get_logger(__name__)

metadata = MetaData()

# ─── Schema Definition ────────────────────────────────────────────────────────

# 1. Road Network (HD Map)
road_network = Table(
    'road_network', metadata,
    Column('id', Integer, primary_key=True),
    Column('road_type', String(50), nullable=False), # e.g., 'straight', 'curve', 'intersection'
    Column('start_x', Float, nullable=False),
    Column('start_y', Float, nullable=False),
    Column('end_x', Float, nullable=False),
    Column('end_y', Float, nullable=False),
    Column('lane_width', Float, default=3.5),
    Column('speed_limit', Float, default=50.0),      # km/h
    Column('curvature', Float, default=0.0),         # 0 for straight
)

# 2. Traffic Signs & Signals
traffic_signs = Table(
    'traffic_signs', metadata,
    Column('id', Integer, primary_key=True),
    Column('sign_type', String(50), nullable=False), # e.g., 'SPEED_30', 'STOP', 'TRAFFIC_LIGHT'
    Column('x', Float, nullable=False),
    Column('y', Float, nullable=False),
    Column('direction_rad', Float, nullable=False),  # Facing direction
    Column('state', String(20), nullable=True),      # 'RED', 'GREEN', 'YELLOW' for lights
)

# 3. Dynamic Objects (V2X)
dynamic_objects = Table(
    'dynamic_objects', metadata,
    Column('id', Integer, primary_key=True),
    Column('object_class', String(50), nullable=False), # 'VEHICLE', 'PEDESTRIAN'
    Column('x', Float, nullable=False),
    Column('y', Float, nullable=False),
    Column('yaw', Float, nullable=False),
    Column('speed', Float, default=0.0),             # m/s
    Column('acceleration', Float, default=0.0),      # m/s^2
    Column('length', Float, nullable=False),
    Column('width', Float, nullable=False),
    Column('last_updated', DateTime, default=datetime.utcnow, onupdate=datetime.utcnow),
    Column('is_ego', Boolean, default=False),
)


# ─── Data Generation ──────────────────────────────────────────────────────────

def get_city_grid() -> list[dict]:
    """Generate a simple Manhattan-style city grid for the road network."""
    roads = []
    block_size = 100.0
    num_blocks = 5
    road_id = 1

    # Horizontal roads
    for r in range(num_blocks + 1):
        y = r * block_size
        roads.append({
            'id': road_id, 'road_type': 'straight',
            'start_x': 0.0, 'start_y': y,
            'end_x': num_blocks * block_size, 'end_y': y,
            'speed_limit': 50.0 if r % 2 == 0 else 30.0
        })
        road_id += 1

    # Vertical roads
    for c in range(num_blocks + 1):
        x = c * block_size
        roads.append({
            'id': road_id, 'road_type': 'straight',
            'start_x': x, 'start_y': 0.0,
            'end_x': x, 'end_y': num_blocks * block_size,
            'speed_limit': 40.0
        })
        road_id += 1

    return roads

def get_signs() -> list[dict]:
    """Place stop signs and traffic lights at intersections."""
    signs = []
    sign_id = 1
    block_size = 100.0
    num_blocks = 5

    for r in range(1, num_blocks):
        for c in range(1, num_blocks):
            x = c * block_size
            y = r * block_size
            
            # Alternate between Stop signs and Traffic Lights
            t_type = 'STOP' if (r+c) % 2 == 0 else 'TRAFFIC_LIGHT'
            state = 'RED' if t_type == 'TRAFFIC_LIGHT' else None
            
            # Place sign slightly before the intersection
            signs.append({
                'id': sign_id, 'sign_type': t_type,
                'x': x - 5.0, 'y': y - 5.0,
                'direction_rad': 0.0, 'state': state
            })
            sign_id += 1
    return signs

def get_npcs() -> list[dict]:
    """Spawn initial NPC vehicles across multiple lanes for testing ADAS."""
    npcs = []
    obj_id = 1
    
    # 1. Ego vehicle starts at origin (Lane 0)
    npcs.append({
        'id': obj_id, 'object_class': 'VEHICLE',
        'x': 50.0, 'y': 0.0, 'yaw': 0.0,
        'speed': 10.0, 'length': 4.5, 'width': 2.0,
        'is_ego': True
    })
    obj_id += 1

    # 2. Slow traffic jam in Ego's lane (Lane 0, y=0.0) -> forces Lane Change
    for i in range(2):
        npcs.append({
            'id': obj_id, 'object_class': 'VEHICLE',
            'x': 100.0 + (i * 20.0), 'y': 0.0, 'yaw': 0.0,
            'speed': 5.0, 'length': 4.5, 'width': 2.0,
            'is_ego': False
        })
        obj_id += 1

    # 3. Car cruising in the Right Lane (Lane 1, y=3.5)
    npcs.append({
        'id': obj_id, 'object_class': 'VEHICLE',
        'x': 80.0, 'y': 3.5, 'yaw': 0.0,
        'speed': 12.0, 'length': 4.5, 'width': 2.0,
        'is_ego': False
    })
    obj_id += 1
    
    # 4. Car cruising in the Left Lane (Lane -1, y=-3.5)
    npcs.append({
        'id': obj_id, 'object_class': 'VEHICLE',
        'x': 60.0, 'y': -3.5, 'yaw': 0.0,
        'speed': 15.0, 'length': 4.5, 'width': 2.0,
        'is_ego': False
    })
    obj_id += 1

    # 5. Add a pedestrian near a crosswalk
    npcs.append({
        'id': obj_id, 'object_class': 'PEDESTRIAN',
        'x': 150.0, 'y': 5.0, 'yaw': 1.57,
        'speed': 1.2, 'length': 0.5, 'width': 0.5,
        'is_ego': False
    })
    obj_id += 1

    return npcs


# ─── Initialization ───────────────────────────────────────────────────────────

def init_db(uri: str) -> None:
    logger.info("connecting_to_db", uri=uri.replace(uri.split('@')[0], '***'))
    
    try:
        # Create database if it doesn't exist (assuming postgres admin connection)
        base_engine = create_engine(uri.rsplit('/', 1)[0] + '/postgres')
        db_name = uri.rsplit('/', 1)[1]
        
        with base_engine.connect() as conn:
            conn.execution_options(isolation_level="AUTOCOMMIT")
            res = conn.execute(text(f"SELECT 1 FROM pg_database WHERE datname='{db_name}'"))
            if not res.fetchone():
                logger.info("creating_database", db_name=db_name)
                conn.execute(text(f"CREATE DATABASE {db_name}"))
        
        # Connect to the target database
        engine = create_engine(uri)
        
        logger.info("dropping_existing_tables")
        metadata.drop_all(engine)
        
        logger.info("creating_schema")
        metadata.create_all(engine)
        
        logger.info("inserting_static_data")
        with engine.begin() as conn:
            conn.execute(road_network.insert(), get_city_grid())
            conn.execute(traffic_signs.insert(), get_signs())
            conn.execute(dynamic_objects.insert(), get_npcs())
            
        logger.info("database_initialized_successfully")

    except Exception as e:
        logger.error("db_init_failed", error=str(e))
        sys.exit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--uri', 
        default='postgresql://postgres:2003@localhost:5432/antigravity_sim',
        help='PostgreSQL connection string'
    )
    args = parser.parse_args()
    
    init_db(args.uri)
