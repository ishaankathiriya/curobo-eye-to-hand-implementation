# Eye-to-Hand Calibration with cuRoboV2 — Detailed Guide

This document explains the exact workflow, and every real
failure mode encountered while building this.

---


## The exact workflow

### Step 1 -- Robot config (`robot.yml`)
A cuRobo robot config describes shape/kinematics only -- link/joint
structure, mesh paths, collision spheres -- independent of any pose. Built
once per robot type from a URDF via cuRobo's `RobotBuilder`:

```bash
python -m curobo.examples.getting_started.build_robot_model \
    --urdf /path/to/robot.urdf \
    --asset-path /path/to/mesh_package_root \
    --tool-frames <end_effector_link_name> \
    --output curobo/content/configs/robot/your_robot.yml \
    --compute-metrics
```

**Common blockers:**
- Mesh URIs using `package://<pkg>/...` need that prefix stripped (plain
  relative paths only), with `--asset-path` pointing at the real package
  root so the stripped paths resolve.
- A joint with a non-axis-aligned rotation axis (e.g. `axis="0.5 0.86603 0"`
  from a CAD/SolidWorks export) will fail deep inside kinematics loading
  with a cryptic `'str' object has no attribute 'value'`. Fix with
  `fix_urdf_joint_axes.py` (see script docstring for the full derivation) --
  it re-expresses the joint's local frame so the axis becomes exactly
  aligned, mathematically compensating the child link and any downstream
  joints so the physical robot is unchanged. **Verify** with an independent
  FK comparison (old vs. fixed URDF, many joint configs) before trusting it.
- `robot.yml` is loaded by **bare filename** (`fr3.yml`), resolved against
  `curobo/content/configs/robot/` -- not an arbitrary path.

### Step 2 -- Capture data (`capture_calibration_data.py`)
```bash
python3 capture_calibration_data.py \
    --depth-topic /camera/aligned_depth_to_color/image_raw \
    --camera-info-topic /camera/aligned_depth_to_color/camera_info \
    --joint-states-topic /joint_states \
    --joint-names joint1 joint2 joint3 joint4 joint5 joint6 \
    --out-dir ./calib_capture
```
Run with **system ROS 2 Python**, arm fully static and visible. Captures
depth + intrinsics + joint state (matched by name, order-safe). See the
script docstring for why this deliberately avoids timestamp-based
synchronization.

### Step 3 -- Define the bounding box (`define_bounding_box.py`)
```bash
python3 define_bounding_box.py --capture-dir ./calib_capture --port 8080
```
Opens Viser showing the **full**, uncropped cloud. Six sliders
(X/Y/Z min/max) recolor points live (green = kept, gray = excluded) and
draw a wireframe box. Tighten until only the robot is green, click
**Confirm Bounding Box** -- writes `bbox.yaml` into the capture directory.

### Step 4 -- Calibrate (`robot_pose_calibration.py`)
```bash
python robot_pose_calibration.py \
    --robot-yaml your_robot.yml \
    --capture-dir ./calib_capture \
    --out cam_to_robot.yml
```
Run in a **cuRobo venv** (torch/curobo installed). Auto-detects
`bbox.yaml`; falls back to `--bbox-min/--bbox-max` if absent. Opens a Viser
UI: click **Global Calibrate (ICP)**, then **Local Calibrate (SDF)**,
**visually verify** the mesh traces the point cloud from multiple angles,
then **Save Pose** -- writes both `T_robot_to_cam` (raw detector output) and
its inverse `T_cam_to_robot` (what you need downstream), explicitly labeled
to avoid the two being conflated.

### Step 5 -- Validate independently (RViz2)
Publish the saved transform as a static TF, then in RViz2 overlay a
**live** depth cloud against a **live**, independently-driven robot model.
This is a stronger check than calibration's own error metrics because it
tests against fresh data (a different joint configuration than the one
used for fitting), catching errors internal metrics structurally cannot.

### Step 6 (optional) -- Multi-robot / multi-frame composition
`compose_transforms.py` handles two cases without hand arithmetic:
- **`robot-to-robot`**: two robots calibrated against the same camera frame
  -> compose directly into a robot-to-robot transform, avoiding
  double-parenting the camera frame with two separate publishers.
- **`retarget-camera-frame`**: re-express a calibration relative to a
  different frame on the same physical camera (e.g. the camera driver's
  own root link instead of a specific optical frame deep in its TF tree),
  using a live TF query for full precision.

## 4. Pitfalls encountered (with root cause and fix)

1. **numpy/opencv ABI mismatch.** Installing cuRobo upgrades a venv's numpy
   to 2.x, breaking any `opencv-python` built against numpy 1.x
   (`AttributeError: _ARRAY_API not found`). Fix: run capture with system
   ROS Python, not the cuRobo venv; if needed,
   `pip install --force-reinstall opencv-python` in the venv.

2. **QoS mismatch silently hangs message synchronization.** Camera
   image/camera_info topics often publish `BEST_EFFORT`; ROS 2's default
   subscriber QoS is `RELIABLE`. Mismatched QoS drops all messages with
   **no error** -- just an indefinite hang. Fix: subscribe with explicit
   `BEST_EFFORT` QoS on sensor topics.


3. **mm-to-m depth conversion bug from casting before checking dtype.**
   `cv2.imread(...).astype(np.float32)` before checking
   `depth.dtype == np.float32` makes that check always true, silently
   skipping mm-to-m conversion -- depth values stay in the hundreds/
   thousands, failing a meters-range filter, giving **zero points after
   crop** with no error. Fix: check the raw array's dtype *before* casting.

4. **Loose bounding box -> plausible-looking wrong convergence.** ~400,000
   cropped points (clearly including background) let Local/SDF refinement
   *increase* error rather than decrease it -- a sign of a worse local
   minimum, not immediately obvious without checking. Fix: tighten the
   crop until point count roughly matches the robot's physical size in
   view (thousands, not hundreds of thousands); always visually confirm
   before saving.

5. **Pose direction ambiguity (`T_cam_to_robot` vs. `T_robot_to_cam`).**
   The detector's raw output maps points from the robot's base frame
   *into* the camera frame -- the opposite of what most downstream uses
   need. Easy to get backwards silently, since both directions produce
   plausible-looking numbers. Fix: compute and save both directions,
   explicitly labeled; sanity-check the dominant translation axis against
   the physically expected mounting geometry.

6. **TF double-parenting from publishing mid-tree.** Publishing a
   calibrated transform directly onto a frame deep inside a driver's own
   internal TF tree (e.g. an optical frame, when the driver's tree also
   parents that same frame from its own root link) gives that frame two
   parents -- invalid in TF2. Symptom: sibling frames report "no transform
   to root" even though the driver is running fine. Fix: compose the
   calibrated transform with the driver's own internal extrinsic (queried
   live via TF for full precision) to attach at the driver's actual root
   instead, using `compose_transforms.py retarget-camera-frame`.

7. **Euler/rotation convention mismatches across libraries.** `scipy`'s
   uppercase `'XYZ'` (extrinsic) and lowercase `'xyz'` (intrinsic) are
   different conventions; `trimesh`/`yourdfpy` parse URDF `rpy=""` using
   the *intrinsic* convention (`trimesh.euler_matrix`'s default, `'sxyz'`,
   equals `scipy`'s lowercase `'xyz'`). Using the wrong one produces a
   valid-looking but numerically different rotation matrix on reload --
   caught only by an independent forward-kinematics comparison, not by
   inspection. **General lesson**: verify library rotation conventions
   empirically (construct a known matrix, round-trip through both
   candidate conventions, compare) rather than trusting documentation or
   memory, whenever crossing between rotation-math libraries.

## 5. Generalizing to a new robot

| Item | What to change |
|---|---|
| Robot config | Build via `RobotBuilder` from the new URDF (Step 1), or reuse an existing cuRobo config if one already covers this robot |
| Mesh URIs | Only if `package://` prefixed -- strip and set `--asset-path` to the real package root |
| Non-aligned joint axes | Run `fix_urdf_joint_axes.py` if the build fails with a joint-type error; verify with an FK diff before proceeding |
| `--tool-frames` | The robot's actual end-effector/TCP link name |
| `--joint-names` | The robot's real `/joint_states` names, in kinematic order |
| Bounding box | Re-defined interactively per robot/camera/mount via `define_bounding_box.py` -- never assume a previous robot's box applies |
| Camera/joint topics | Whatever the specific driver actually publishes |

Nothing about the ICP + SDF algorithm itself changes between robots -- only
these inputs.
