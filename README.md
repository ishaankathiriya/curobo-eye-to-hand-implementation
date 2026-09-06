# cuRoboV2 Eye-to-Hand Calibration

Calibrate a fixed depth camera to a robot arm's base frame using
[cuRoboV2](https://github.com/NVlabs/curobo)'s built-in ICP + SDF pose
detection — no checkerboard, no markers. This repo fills in the practical
gaps between cuRoboV2's paper description and its actual public reference
implementation (which is synthetic-data-only), wiring the same algorithm up
to a real ROS 2 depth camera and robot.

Validated end-to-end on a **Franka FR3** against a single top-down **Intel RealSense D455**, confirmed by
overlaying a live point cloud on the live robot model in RViz2.

**Read [`docs/CALIBRATION_GUIDE.md`](docs/CALIBRATION_GUIDE.md) for the exact workflow, and every failure mode I hit along the way.** 
This README is just the quick-start.

## How it works, in one paragraph

The robot's forward kinematics gives you its exact 3D shape at any joint
configuration, in its own base frame. The camera observes that same
physical shape as a point cloud, in its own frame. Calibration finds the
rigid transform that reconciles the two: first a global search (many ICP
hypotheses, since no initial guess is available), then local refinement
(Levenberg-Marquardt against the mesh's signed distance field).

## Requirements

- [cuRoboV2](https://github.com/NVlabs/curobo) installed in a Python venv,
  **with a working GPU kernel backend**:
  `pip install 'cuda-core[cu12]'` (or `cu11`, matching your CUDA toolkit)
- ROS 2, with your robot's driver (`/joint_states`, `/robot_description`)
  and a depth camera driver (depth + `camera_info`, ideally
  depth-aligned-to-color) both running
- Two separate Python environments: **system ROS 2 Python** for capture
  (`rclpy`, `cv_bridge`), and the **cuRobo venv** for calibration
  (`torch`, `curobo`, GPU access). Installing cuRobo into a venv upgrades
  its numpy, which breaks any numpy-1.x-compiled `opencv-python` sharing
  that venv — keep them separate.

## Quick start

```bash
# --- 1. One-time per robot type: build a cuRobo robot config ---
python -m curobo.examples.getting_started.build_robot_model \
    --urdf /path/to/your_robot.urdf \
    --asset-path /path/to/mesh_package_root \
    --tool-frames <end_effector_link> \
    --output curobo/content/configs/robot/your_robot.yml \
    --compute-metrics
# If this fails with a joint-type error, see scripts/fix_urdf_joint_axes.py

# --- 2. Capture one synchronized snapshot (system ROS 2 Python) ---
source /opt/ros/<distro>/setup.bash
source ~/<your_robot_ws>/install/setup.bash
python3 scripts/capture_calibration_data.py \
    --depth-topic /camera/aligned_depth_to_color/image_raw \
    --camera-info-topic /camera/aligned_depth_to_color/camera_info \
    --joint-states-topic /joint_states \
    --joint-names joint1 joint2 joint3 joint4 joint5 joint6 \
    --out-dir ./calib_capture
# Arm must be fully STATIC and visible to the camera.

# --- 3. Interactively crop to just the robot (cuRobo venv) ---
source ~/your_curobo_venv/bin/activate
python3 scripts/define_bounding_box.py --capture-dir ./calib_capture --port 8080
# Open the printed URL, drag sliders until only the robot is green,
# click "Confirm Bounding Box".

# --- 4. Run calibration ---
python3 scripts/robot_pose_calibration.py \
    --robot-yaml your_robot.yml \
    --capture-dir ./calib_capture \
    --out cam_to_robot.yml
# Click Global Calibrate (ICP) -> Local Calibrate (SDF) -> visually verify
# the mesh traces the point cloud -> Save Pose.

# --- 5. Validate independently in RViz2 ---
ros2 run tf2_ros static_transform_publisher \
    --x <x> --y <y> --z <z> --qx <qx> --qy <qy> --qz <qz> --qw <qw> \
    --frame-id <robot_base_frame> --child-frame-id <camera_optical_frame>
# RViz2: Fixed Frame = robot base, add RobotModel + a live depth/point-cloud
# display. Confirm they visually overlay.
```

## Repo structure

```
scripts/
  capture_calibration_data.py   Capture synchronized depth + intrinsics + joint state
  define_bounding_box.py        Interactive Viser tool to crop the point cloud to the robot
  robot_pose_calibration.py     ICP (global) + SDF (local) calibration, interactive Viser UI
  fix_urdf_joint_axes.py        Fix non-axis-aligned joint axes cuRobo's JointType can't represent
  compose_transforms.py         Compose calibrated transforms (multi-robot, or re-basing to a
                                 different frame on the same camera)
docs/
  CALIBRATION_GUIDE.md          Full theory, exact workflow, and pitfalls encountered
```

## Attribution

Built on top of [NVlabs/curobo](https://github.com/NVlabs/curobo)
(Apache 2.0). This repo does not vendor cuRobo — install it separately.
