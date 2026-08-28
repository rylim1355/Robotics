# Robotics

Starter assets for a quick data-science-friendly detector demo.

Files added:
- `src/detector.py`: Run a pretrained Faster R-CNN on webcam/video.
- `scripts/eval.py`: Small CSV-based precision/recall helper.
- `notebooks/starter.ipynb`: Notebook wrapper to run the detector.
- `requirements.txt` and `.gitignore`.

Quick start

1. Create a virtual environment and install dependencies:

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Unix
source venv/bin/activate
pip install -r requirements.txt
```

2. Run the detector on your webcam:

```bash
python src/detector.py --source 0 --device cpu --score 0.6
```

3. Evaluate predictions (example):

```bash
python scripts/eval.py ground_truth.csv predictions.csv
```

Notes
- The detector uses `torchvision`'s pretrained Faster R-CNN. For low-latency demos prefer a lightweight model (YOLOv5/YOLOv8 or MobileNet-SSD) and/or convert to ONNX/TensorRT.

ROS quick examples

If your robot accepts velocity commands on `cmd_vel`, these small example scripts publish a negative `linear.x` to make the robot go backwards.

- ROS1 (run after sourcing your ROS env):

```bash
python ros/go_back_ros1.py --speed 0.2 --duration 2.0
```

- ROS2 (run after sourcing your ROS2 env):

```bash
python ros/go_back_ros2.py --speed 0.2 --duration 2.0
```

Ensure your robot driver or simulator is subscribed to the `cmd_vel` topic and that running these scripts is safe in your environment.

