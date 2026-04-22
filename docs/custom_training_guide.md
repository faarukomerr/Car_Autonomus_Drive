# 🎯 Custom YOLO Model Training Guide

> How to train a custom YOLOv8 model on your own dataset for the Antigravity ADAS project.

---

## When Do You Need Custom Training?

The pretrained YOLOv8 models (COCO dataset) handle general objects well. You need custom training when:

| Scenario | Example |
|---|---|
| Specific traffic signs | European vs. US vs. Turkish road signs |
| Rare object classes | Construction cones, road barriers, emergency vehicles |
| Domain-specific accuracy | CARLA simulator has different visual style than real world |
| Adding new classes | Speed bumps, potholes, lane markers |

---

## Step 1: Prepare Your Dataset

### Directory Structure

```
datasets/
└── antigravity_signs/
    ├── images/
    │   ├── train/       # 80% of images
    │   │   ├── img_0001.jpg
    │   │   └── ...
    │   └── val/         # 20% of images
    │       ├── img_0501.jpg
    │       └── ...
    ├── labels/
    │   ├── train/       # One .txt per image
    │   │   ├── img_0001.txt
    │   │   └── ...
    │   └── val/
    │       ├── img_0501.txt
    │       └── ...
    └── data.yaml        # Dataset config
```

### Label Format (YOLO)

Each `.txt` file contains one line per object:

```
<class_id> <x_center> <y_center> <width> <height>
```

All values are **normalized** (0.0 to 1.0) relative to image dimensions.

**Example** (`img_0001.txt`):
```
0 0.45 0.62 0.12 0.18
2 0.78 0.55 0.08 0.10
```

### Dataset Config (`data.yaml`)

```yaml
path: ./datasets/antigravity_signs
train: images/train
val: images/val

nc: 5  # number of classes
names:
  0: speed_limit
  1: stop_sign
  2: yield_sign
  3: no_entry
  4: traffic_light
```

### Labeling Tools

| Tool | Type | Recommended For |
|---|---|---|
| [Label Studio](https://labelstud.io/) | Web | Teams, complex projects |
| [CVAT](https://cvat.org/) | Web | Large-scale annotation |
| [Roboflow](https://roboflow.com/) | Web + API | Quick start, auto-augmentation |
| [labelImg](https://github.com/heartexlabs/labelImg) | Desktop | Simple, offline |

---

## Step 2: Collect Data from CARLA

Use this script to automatically capture labeled training data from the simulator:

```python
"""capture_training_data.py — Auto-label objects from CARLA ground truth."""

import carla
import cv2
import numpy as np
import os

def capture_dataset(num_frames=1000, output_dir="datasets/carla_objects"):
    client = carla.Client("localhost", 2000)
    world = client.get_world()

    # Setup camera + vehicle (see run_autopilot.py for full setup)
    # ...

    os.makedirs(f"{output_dir}/images/train", exist_ok=True)
    os.makedirs(f"{output_dir}/labels/train", exist_ok=True)

    for i in range(num_frames):
        world.tick()

        # Get camera image
        # ... (from sensor callback)

        # Get ground-truth bounding boxes from CARLA
        actors = world.get_actors()
        vehicles = actors.filter("vehicle.*")
        walkers = actors.filter("walker.*")

        # Project 3D positions to 2D using the camera matrix
        # ... (use carla.CameraTransform for projection)

        # Save image + labels in YOLO format
        cv2.imwrite(f"{output_dir}/images/train/frame_{i:06d}.jpg", image)
        with open(f"{output_dir}/labels/train/frame_{i:06d}.txt", "w") as f:
            for bbox in projected_bboxes:
                f.write(f"{cls_id} {cx} {cy} {w} {h}\n")
```

---

## Step 3: Train the Model

```python
from ultralytics import YOLO

# Load a pretrained base model
model = YOLO("yolov8n.pt")  # nano — fastest
# model = YOLO("yolov8s.pt")  # small — better accuracy
# model = YOLO("yolov8m.pt")  # medium — best balance

# Train on your dataset
results = model.train(
    data="datasets/antigravity_signs/data.yaml",
    epochs=100,
    imgsz=640,
    batch=16,
    device="cuda",          # or "mps" for Apple Silicon
    patience=20,            # early stopping
    save=True,
    project="runs/train",
    name="antigravity_v1",
    # Augmentation
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    flipud=0.0,             # no vertical flip (driving images)
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.1,
)
```

### Training Tips

| Tip | Why |
|---|---|
| Start from pretrained weights | Transfer learning converges 5-10× faster |
| Use YOLOv8n for real-time, YOLOv8s for accuracy | Trade-off: 6ms vs. 12ms per frame |
| Minimum 500 images per class | Less → overfitting |
| Use aggressive augmentation | `mosaic=1.0` effectively 4× your dataset |
| Set `flipud=0.0` | Traffic signs shouldn't be upside-down |
| Monitor mAP@0.5 on validation set | Stop training when it plateaus |

---

## Step 4: Evaluate

```python
# Validate on the test set
metrics = model.val()
print(f"mAP@0.5:    {metrics.box.map50:.3f}")
print(f"mAP@0.5:95: {metrics.box.map:.3f}")

# Per-class results
for i, name in enumerate(model.names.values()):
    print(f"  {name}: AP={metrics.box.ap50[i]:.3f}")
```

---

## Step 5: Export & Deploy

```python
# Export to ONNX for faster inference
model.export(format="onnx", imgsz=640, half=True)

# Export to TensorRT (NVIDIA GPUs — fastest)
model.export(format="engine", imgsz=640, half=True)

# Use in Antigravity
from antigravity.perception.object_detector import ObjectDetector, ObjectDetectorConfig

config = ObjectDetectorConfig(
    model_path="runs/train/antigravity_v1/weights/best.pt",
    device="cuda",
    half_precision=True,
)
detector = ObjectDetector(config)
```

### Export Formats & Speed

| Format | Platform | Inference Time (640px) | Size |
|---|---|---|---|
| PyTorch (.pt) | Any | ~12 ms | 6 MB |
| ONNX (.onnx) | Any | ~8 ms | 6 MB |
| TensorRT (.engine) | NVIDIA GPU | ~3 ms | 4 MB |
| CoreML (.mlmodel) | Apple | ~5 ms | 6 MB |

---

## Step 6: Integrate

Update `configs/default.yaml` to point to your custom model:

```yaml
perception:
  object_detection:
    model: "runs/train/antigravity_v1/weights/best.pt"
    confidence_threshold: 0.45
    device: "cuda"
```
