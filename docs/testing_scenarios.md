# 🧪 Antigravity ADAS — Testing Scenarios

> Comprehensive test plan for validating the Antigravity autonomous driving system across safety-critical scenarios.

---

## Test Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    Test Pyramid                              │
│                                                              │
│                      ╱  ╲        CARLA end-to-end           │
│                    ╱  E2E  ╲     (4 scenarios)              │
│                  ╱──────────╲                                │
│                ╱  Integration  ╲  Multi-module pipelines     │
│              ╱──────────────────╲ (decision + control)      │
│            ╱      Unit Tests      ╲  Individual functions   │
│          ╱──────────────────────────╲ (100+ cases)          │
└──────────────────────────────────────────────────────────────┘
```

---

## Scenario 1: Pedestrian Crossing

### 1.1 — Stationary Pedestrian on Road

| Item | Detail |
|---|---|
| **ID** | `TC-PED-001` |
| **Description** | Pedestrian standing in the ego lane at 30m, ego approaching at 50 km/h |
| **Pre-conditions** | Ego at cruising speed, clear weather, straight road |
| **Trigger** | Pedestrian detected by YOLO at distance < 15m |
| **Expected Outcome** | Decision engine fires `PedestrianBrakeRule` (priority 90). Vehicle decelerates proportionally. If distance < 5m and TTC < 1.5s, `EmergencyBrakeRule` fires with full brake. Vehicle stops with > 1m clearance. |
| **Pass Criteria** | ✅ State → STOP or EMERGENCY_BRAKE · ✅ Final speed = 0 · ✅ No collision |
| **Performance** | Detection latency < 100ms · Brake response < 200ms from first detection |

### 1.2 — Pedestrian Crossing Left-to-Right

| Item | Detail |
|---|---|
| **ID** | `TC-PED-002` |
| **Description** | Pedestrian crosses from left sidewalk to right at 1.5 m/s, ego at 40 km/h |
| **Expected Outcome** | Proportional braking when pedestrian enters danger zone (15m). If pedestrian clears the lane, resume cruising. |
| **Pass Criteria** | ✅ Brake applied within 2 ticks of detection · ✅ Speed reduced to < 15 km/h at closest approach · ✅ Resumes lane_follow after pedestrian clears |

### 1.3 — Multiple Pedestrians (Crowd)

| Item | Detail |
|---|---|
| **ID** | `TC-PED-003` |
| **Description** | Group of 5+ pedestrians detected, nearest at 20m |
| **Expected Outcome** | System reacts to the nearest pedestrian. Brake force proportional to closest distance, not count. |
| **Pass Criteria** | ✅ Decision based on nearest object · ✅ No false-negative (missed pedestrian) |

### 1.4 — Failure Case: Occluded Pedestrian

| Item | Detail |
|---|---|
| **ID** | `TC-PED-F01` |
| **Description** | Pedestrian steps out from behind a parked vehicle at 8m |
| **Known Limitation** | Late detection due to occlusion. System may not stop in time at > 40 km/h |
| **Mitigation** | Emergency brake rule covers TTC < 1.5s. Speed limits in urban zones reduce severity. |
| **Expected Metrics** | Detection delay: 2–4 frames (100–200ms). Stopping distance at 40 km/h: ~12m |

---

## Scenario 2: Traffic Jam

### 2.1 — Gradual Congestion Entry

| Item | Detail |
|---|---|
| **ID** | `TC-TJ-001` |
| **Description** | Vehicle ahead decelerates from 60 to 10 km/h over 10 seconds |
| **Trigger** | SafeFollowRule (vehicle < 2-second gap) → TrafficJamRule (speed < 30, vehicle < 15m) |
| **Expected Outcome** | Smooth deceleration, maintaining 2-second gap. Transition: LANE_FOLLOW → LANE_FOLLOW (safe follow) → TRAFFIC_JAM |
| **Pass Criteria** | ✅ No collision · ✅ Gap maintained > 3m · ✅ Smooth throttle (no oscillation) · ✅ State = TRAFFIC_JAM at < 30 km/h |
| **Performance** | PID output jitter < 0.05 throttle units over 10 ticks |

### 2.2 — Stop-and-Go Traffic

| Item | Detail |
|---|---|
| **ID** | `TC-TJ-002` |
| **Description** | Vehicle ahead alternates between 0 and 20 km/h every 5 seconds |
| **Expected Outcome** | Ego follows the pattern smoothly. Rate-limited output prevents jerky behavior. |
| **Pass Criteria** | ✅ Max throttle change < 0.1/tick · ✅ Max brake change < 0.2/tick · ✅ Gap maintained 3–15m |

### 2.3 — Traffic Clears

| Item | Detail |
|---|---|
| **ID** | `TC-TJ-003` |
| **Description** | Lead vehicle accelerates away after traffic jam |
| **Expected Outcome** | Transition TRAFFIC_JAM → LANE_FOLLOW. Ego accelerates back to speed limit. |
| **Pass Criteria** | ✅ Transition happens within 3 seconds of gap > 15m · ✅ Target speed = speed limit |

### 2.4 — Failure Case: Cut-In Vehicle

| Item | Detail |
|---|---|
| **ID** | `TC-TJ-F01` |
| **Description** | Vehicle cuts in front at close range (5m) during congestion |
| **Known Limitation** | 1–2 frame detection delay. If cut-in is at < 3m, emergency brake may fire. |
| **Expected Metrics** | Reaction time: 50–100ms. Emergency brake threshold: TTC < 1.5s |

---

## Scenario 3: Stop Sign Reaction

### 3.1 — Standard Stop Sign Approach

| Item | Detail |
|---|---|
| **ID** | `TC-SS-001` |
| **Description** | Stop sign detected at 30m, ego at 50 km/h, straight approach |
| **Trigger** | `RedLightStopRule` fires when stop sign distance < 25m |
| **Expected Outcome** | Controlled deceleration (brake = 0.6). Vehicle stops before the sign. |
| **Pass Criteria** | ✅ State = STOP · ✅ Final speed = 0 · ✅ Stopped within 0–3m before sign position |

### 3.2 — Red Traffic Light

| Item | Detail |
|---|---|
| **ID** | `TC-SS-002` |
| **Description** | Traffic light turns RED while ego is 40m away at 50 km/h |
| **Expected Outcome** | `RedLightStopRule` fires immediately. Smooth deceleration to stop. |
| **Pass Criteria** | ✅ State = STOP within 1 tick of RED detection · ✅ No intersection overshoot |

### 3.3 — Speed Sign Compliance

| Item | Detail |
|---|---|
| **ID** | `TC-SS-003` |
| **Description** | Speed limit changes from 50 to 30 km/h (sign detected) |
| **Trigger** | `SpeedSignRule` fires when ego speed > limit + 3 km/h |
| **Expected Outcome** | Gradual deceleration to 30 km/h. PID settles within 5 seconds. |
| **Pass Criteria** | ✅ Steady-state speed = 30 ± 2 km/h · ✅ No overshoot below 25 km/h |

### 3.4 — Failure Case: Misclassified Sign

| Item | Detail |
|---|---|
| **ID** | `TC-SS-F01` |
| **Description** | A billboard is misclassified as a stop sign (false positive) |
| **Known Limitation** | YOLO + CNN classifier may misclassify non-standard signs |
| **Mitigation** | Confidence threshold (0.45) filters low-confidence detections. Two-stage pipeline reduces FP rate. |
| **Expected Metrics** | False positive rate: < 2% at conf > 0.45 |

---

## Scenario 4: Lane Departure

### 4.1 — Gradual Drift Right

| Item | Detail |
|---|---|
| **ID** | `TC-LD-001` |
| **Description** | Vehicle slowly drifts 0.5m right of lane center on a straight road |
| **Trigger** | `LaneCorrectionRule` fires when |offset| > 0.3m |
| **Expected Outcome** | Proportional steering correction: `steer = -offset × 2.0`. Vehicle returns to center. |
| **Pass Criteria** | ✅ Correction applied within 2 ticks · ✅ Offset returns to < 0.3m within 3 seconds · ✅ Steer direction: left (negative) for right drift |

### 4.2 — Curve Navigation

| Item | Detail |
|---|---|
| **ID** | `TC-LD-002` |
| **Description** | Approaching a curve with curvature κ = 0.01 (radius ~100m) at 60 km/h |
| **Trigger** | `CurveSpeedRule` fires when curvature > 0.005 |
| **Expected Outcome** | Speed reduced based on curvature. Lateral controller handles cross-track error through the curve. |
| **Pass Criteria** | ✅ Speed reduced before curve entry · ✅ Lane offset < 0.5m through entire curve · ✅ No lane invasion events |

### 4.3 — Lane Change Scenario

| Item | Detail |
|---|---|
| **ID** | `TC-LD-003` |
| **Description** | Ego changes lane to avoid a slow vehicle. |
| **Expected Outcome** | Smooth steering transition. Speed maintained. Return to lane_follow after change. |
| **Pass Criteria** | ✅ No collision · ✅ Steer rate < 1.0/s · ✅ Total time < 5s |

### 4.4 — Failure Case: Missing Lane Markings

| Item | Detail |
|---|---|
| **ID** | `TC-LD-F01` |
| **Description** | Faded or absent lane markings (construction zone) |
| **Known Limitation** | Lane detector returns `detected=False`. No correction applied. |
| **Mitigation** | System falls back to trajectory-based lateral control if available. SafeFollowRule still active. |

---

## Performance Requirements

| Metric | Target | How to Measure |
|---|---|---|
| **Camera FPS** | ≥ 20 Hz | `sensor_manager.get_frame_count() / elapsed` |
| **Perception latency** | < 100 ms per frame | `time.perf_counter()` around `detect()` call |
| **Decision latency** | < 5 ms per tick | `DecisionMetrics.total_time_ms` |
| **Control latency** | < 2 ms per tick | PID `compute()` timing |
| **End-to-end latency** | < 150 ms (sense → act) | Full pipeline timing in `run_simulation.py` |
| **Detection accuracy** | mAP@0.5 > 0.70 | Evaluated on annotated CARLA frames |
| **Lane detection rate** | > 90% on marked roads | `lane_info.detected` over N frames |
| **Collision rate** | 0 per scenario | `sensor_manager.collision_count` |
| **Lane invasion rate** | < 5 per 1000 ticks | `sensor_manager.lane_invasion_count` |
| **PID steady-state error** | < 2 km/h | `|ego.speed - target_speed|` after settling |
| **Throttle jitter** | < 0.05 units/tick | `std(throttle_history[-50:])` |

---

## Test Execution Matrix

| Scenario | Unit Test | Integration Test | CARLA E2E | Regression |
|---|---|---|---|---|
| TC-PED-001 Stationary pedestrian | ✅ `test_ped_close_triggers_brake` | ✅ `test_ped_scenario_pipeline` | ✅ CARLA script | CI/CD |
| TC-PED-002 Crossing pedestrian | — | ✅ `test_ped_clear_resumes` | ✅ CARLA script | CI/CD |
| TC-TJ-001 Congestion entry | ✅ `test_traffic_jam_triggers` | ✅ `test_tj_pipeline` | ✅ CARLA script | CI/CD |
| TC-TJ-002 Stop-and-go | — | ✅ `test_stop_and_go` | ✅ CARLA script | CI/CD |
| TC-SS-001 Stop sign | ✅ `test_stop_sign_triggers` | ✅ `test_stop_sign_pipeline` | ✅ CARLA script | CI/CD |
| TC-SS-003 Speed sign | ✅ `test_speed_over_limit` | ✅ `test_speed_compliance` | ✅ CARLA script | CI/CD |
| TC-LD-001 Lane drift | ✅ `test_lane_offset_triggers` | ✅ `test_lane_correction_pipeline` | ✅ CARLA script | CI/CD |
| TC-LD-002 Curve speed | ✅ `test_curve_triggers` | ✅ `test_curve_pipeline` | ✅ CARLA script | CI/CD |
