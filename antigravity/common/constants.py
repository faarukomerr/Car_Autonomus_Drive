"""
antigravity.common.constants — System-wide constants and default values.
"""

# ─── Simulation ───────────────────────────────────────────────────────────────

DEFAULT_HOST = "localhost"
DEFAULT_PORT = 2000
DEFAULT_TIMEOUT = 10.0
DEFAULT_TICK_RATE = 20  # Hz

# ─── Perception ───────────────────────────────────────────────────────────────

DEFAULT_CONFIDENCE_THRESHOLD = 0.5
DEFAULT_NMS_IOU = 0.45
DEFAULT_CANNY_LOW = 50
DEFAULT_CANNY_HIGH = 150
DEFAULT_HOUGH_THRESHOLD = 50

# ─── Planning ─────────────────────────────────────────────────────────────────

EMERGENCY_BRAKE_TTC = 1.5          # seconds — time-to-collision threshold
SAFETY_MARGIN = 2.0                # meters — buffer ahead of ego
REPLAN_INTERVAL = 0.5              # seconds

# ─── Control ──────────────────────────────────────────────────────────────────

MAX_THROTTLE = 0.75
MAX_BRAKE = 0.3
MAX_STEERING = 1.0

PID_KP = 1.0
PID_KI = 0.1
PID_KD = 0.05

STANLEY_K = 0.5
STANLEY_K_SOFT = 1.0

# ─── Features ─────────────────────────────────────────────────────────────────

AUTOPILOT_MAX_SPEED_KMH = 90
TJA_MAX_SPEED_KMH = 60
TJA_MIN_GAP = 3.0                 # meters
TJA_STOP_THRESHOLD = 0.5          # m/s

# ─── Unit Conversions ─────────────────────────────────────────────────────────

KMH_TO_MS = 1.0 / 3.6
MS_TO_KMH = 3.6
