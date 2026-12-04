# Eye-to-hand calibration for any robot arm, adapted from cuRoboV2's
# curobo/examples/reference/robot_pose_calibration.py demo (which is
# synthetic-only) to work against real camera + joint data.
#
# Consumes files produced by capture_calibration_data.py, optionally refined
# by define_bounding_box.py:
#   <capture-dir>/depth.png
#   <capture-dir>/camera_info.yaml
#   <capture-dir>/joint_state.yaml
#   <capture-dir>/bbox.yaml            (optional, from define_bounding_box.py)
#
# Usage:
#   python robot_pose_calibration.py \
#       --robot-yaml your_robot.yml \
#       --capture-dir ./calib_capture \
#       --out cam_to_robot.yml
#


from __future__ import annotations

import argparse
import os
import threading
import time

import cv2
import numpy as np
import torch
import yaml

from curobo.kinematics import Kinematics, KinematicsCfg
from curobo.perception import (
    DetectorCfg,
    PoseDetector,
    RobotMesh,
    SDFDetectorCfg,
    SDFPoseDetector,
)
from curobo.types import DeviceCfg, Pose
from curobo.viewer import ViserVisualizer


# Robot + joint state
def load_robot(robot_yaml: str, device: str = "cuda:0") -> Kinematics:
    device_cfg = DeviceCfg(device=torch.device(device))
    kin_cfg = KinematicsCfg.from_robot_yaml_file(
        file_path=robot_yaml,
        device_cfg=device_cfg,
        load_tool_frames_with_mesh=True,
    )
    return Kinematics(kin_cfg)


def load_joint_angles(kinematics: Kinematics, joint_state_path: str, device: str) -> torch.Tensor:
    """Load captured joint angles and reorder to match kinematics.joint_names."""
    with open(joint_state_path) as f:
        data = yaml.safe_load(f)
    name_to_val = dict(zip(data["joint_names"], data["joint_positions"]))

    default = kinematics.default_joint_position.squeeze().cpu().numpy().copy()
    values = default.tolist()
    matched = 0
    for i, jname in enumerate(kinematics.joint_names):
        if jname in name_to_val:
            values[i] = name_to_val[jname]
            matched += 1

    print(f"  Matched {matched}/{len(kinematics.joint_names)} joints from captured state "
          f"(unmatched joints kept at default -- check this is expected, e.g. mimic/gripper joints)")
    return torch.tensor([values], dtype=torch.float32, device=device)



# Camera observation
def load_bbox(capture_dir: str, cli_bbox_min, cli_bbox_max, full_extent_min=None, full_extent_max=None):
    """Prefer an interactively-defined bbox.yaml; fall back to CLI args."""
    bbox_path = os.path.join(capture_dir, "bbox.yaml")
    if os.path.exists(bbox_path):
        with open(bbox_path) as f:
            data = yaml.safe_load(f)
        print(f"  Using interactively-defined bbox from {bbox_path}")
        return np.array(data["bbox_min"]), np.array(data["bbox_max"])
    print("  No bbox.yaml found -- using --bbox-min/--bbox-max CLI arguments "
          "(consider running define_bounding_box.py first for a visual crop)")
    return np.array(cli_bbox_min), np.array(cli_bbox_max)


def load_depth_pointcloud(
    depth_path: str,
    camera_info_path: str,
    bbox_min: tuple[float, float, float],
    bbox_max: tuple[float, float, float],
    device: str,
    max_points: int = 20000,
) -> torch.Tensor:
    with open(camera_info_path) as f:
        intr = yaml.safe_load(f)
    fx, fy, cx, cy = intr["fx"], intr["fy"], intr["cx"], intr["cy"]

    depth_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depth_raw is None:
        raise FileNotFoundError(f"Could not read depth image: {depth_path}")

    # Decide units from the RAW array, before casting to float32 destroys
    # the dtype signal. RealSense uint16 depth is millimeters.
    is_millimeters = depth_raw.dtype != np.float32
    depth = depth_raw.astype(np.float32)
    if is_millimeters:
        depth = depth / 1000.0
    print(f"  Depth raw dtype: {depth_raw.dtype}, converted range: "
          f"[{depth[depth > 0].min():.3f}, {depth.max():.3f}] m")

    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = (depth > 0.05) & (depth < 5.0)

    z = depth[valid]
    x = (us[valid] - cx) * z / fx
    y = (vs[valid] - cy) * z / fy
    points_cam = np.stack([x, y, z], axis=-1)

    bbox_min_np = np.array(bbox_min)
    bbox_max_np = np.array(bbox_max)
    in_box = np.all((points_cam >= bbox_min_np) & (points_cam <= bbox_max_np), axis=-1)
    points_cam = points_cam[in_box]

    print(f"  Intrinsics used: fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}")
    print(f"  Points before crop: {valid.sum()}, after bbox crop: {len(points_cam)}")

    if len(points_cam) > max_points:
        idx = np.random.choice(len(points_cam), max_points, replace=False)
        points_cam = points_cam[idx]

    return torch.tensor(points_cam, dtype=torch.float32, device=device)


# Save calibrated pose
def invert_pose(position, quaternion):
    """Invert an SE(3) pose given as position [x,y,z] and quaternion [w,x,y,z].

    If `pose` maps points from frame A into frame B (p_B = R*p_A + t), this
    returns the pose that maps points from frame B into frame A.
    """
    w, x, y, z = quaternion
    # Inverse rotation = conjugate (valid since quaternion is unit-norm)
    q_inv = np.array([w, -x, -y, -z], dtype=np.float64)

    def rotate(q, v):
        qw, qx, qy, qz = q
        u = np.array([qx, qy, qz])
        v = np.array(v, dtype=np.float64)
        cross1 = np.cross(u, v)
        cross2 = np.cross(u, cross1)
        return v + 2 * qw * cross1 + 2 * cross2

    t_inv = -rotate(q_inv, position)
    return t_inv.tolist(), q_inv.tolist()


def quat_mul_wxyz(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def rpy_to_wxyz(roll, pitch, yaw):
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def save_pose(pose: Pose, out_path: str):
    pos = pose.position.squeeze().detach().cpu().numpy().tolist()
    quat = pose.quaternion.squeeze().detach().cpu().numpy().tolist()

    pos_inv, quat_inv = invert_pose(pos, quat)

    data = {
        "T_robot_to_cam": {
            "position": pos,
            "quaternion": quat,
            "note": "Apply to a point in the ROBOT BASE frame to get it in the CAMERA frame. "
                    "This is the raw output of the pose detector.",
        },
        "T_cam_to_robot": {
            "position": pos_inv,
            "quaternion": quat_inv,
            "note": "Apply to a point in the CAMERA frame to get it in the ROBOT BASE frame. "
                    "This is what you typically want for transforming camera "
                    "observations (e.g. a live point cloud) into the robot's planning frame, "
                    "or for a static cam->robot_base TF.",
        },
    }
    with open(out_path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    print(f"  Saved calibrated pose (both directions) to {out_path}")
    print(f"    T_robot_to_cam position: {[round(v, 4) for v in pos]}")
    print(f"    T_cam_to_robot position: {[round(v, 4) for v in pos_inv]}")


def main():
    parser = argparse.ArgumentParser(description="Eye-to-Hand Calibration (ICP + SDF, cuRoboV2)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--robot-yaml", required=True,
                         help="Bare filename of a robot config already in "
                              "curobo/content/configs/robot/, e.g. fr3.yml")
    parser.add_argument("--capture-dir", required=True, help="dir from capture_calibration_data.py")
    parser.add_argument("--bbox-min", type=float, nargs=3, default=[-0.6, -0.6, 0.1],
                         help="Fallback bbox min (camera frame, meters) if bbox.yaml absent")
    parser.add_argument("--bbox-max", type=float, nargs=3, default=[0.6, 0.6, 1.5],
                         help="Fallback bbox max (camera frame, meters) if bbox.yaml absent")
    parser.add_argument("--out", default="cam1_to_robot1.yml")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    device = args.device
    depth_path = os.path.join(args.capture_dir, "depth.png")
    camera_info_path = os.path.join(args.capture_dir, "camera_info.yaml")
    joint_state_path = os.path.join(args.capture_dir, "joint_state.yaml")

    print("\n" + "=" * 60)
    print("Eye-to-Hand Calibration")
    print("=" * 60 + "\n")

    print(f"Loading robot ({args.robot_yaml})...")
    kinematics = load_robot(args.robot_yaml, device)
    print(f"  Loaded {len(kinematics.joint_names)} joints: {kinematics.joint_names}")

    print("\nLoading captured joint state...")
    joint_angles = load_joint_angles(kinematics, joint_state_path, device)
    print(f"  Joint angles (rad): {joint_angles.squeeze().tolist()}")

    print("\nCreating robot mesh at captured configuration...")
    robot_mesh = RobotMesh.from_kinematics(kinematics, device=device)
    robot_mesh.update(joint_angles)
    print(f"  Mesh: {robot_mesh.n_vertices:,} vertices, {robot_mesh.n_faces:,} faces")
    robot_trimesh = robot_mesh.get_trimesh()
    robot_trimesh.visual.vertex_colors = [255, 140, 0, 200]

    print(f"\nLoading depth frame from {depth_path}...")
    bbox_min, bbox_max = load_bbox(args.capture_dir, args.bbox_min, args.bbox_max)
    observed_points = load_depth_pointcloud(
        depth_path, camera_info_path,
        tuple(bbox_min.tolist()), tuple(bbox_max.tolist()), device,
    )
    observed_points_np = observed_points.cpu().numpy()
    print(f"  Final observed points: {observed_points.shape}")
    if observed_points.shape[0] < 200:
        print("  WARNING: very few points in bbox -- widen --bbox-min/--bbox-max, "
              "or double check the arm is actually in the depth frame.")

    print("\nInitializing detectors...")
    icp_config = DetectorCfg(
        n_mesh_points_coarse=500,
        n_observed_points_coarse=2000,
        n_mesh_points_fine=2000,
        n_observed_points_fine=5000,
        n_rotation_samples=32,
        device_cfg=DeviceCfg(device=torch.device(device)),
    )
    icp_detector = PoseDetector(robot_mesh, icp_config)

    sdf_config = SDFDetectorCfg(
        max_iterations=10, inner_iterations=2,
        n_points=min(2000, observed_points.shape[0]), use_huber=True,
    )
    sdf_detector = SDFPoseDetector(robot_mesh, sdf_config)
    print("  Detectors ready")

    print(f"\nStarting Viser server on port {args.port}...")
    cpu_cfg = DeviceCfg(device=torch.device("cpu"), dtype=torch.float32)
    viser = ViserVisualizer(
        content_path=None,
        device_cfg=cpu_cfg,
        add_robot_to_scene=False,
        connect_ip="0.0.0.0",
        connect_port=args.port,
        initialize_viser=True,
        add_control_frames=False,
        visualize_robot_spheres=False,
    )
    print(f"  Viser: http://localhost:{args.port}")

    state = {"is_calibrating": False, "js_changed": True, "last_pose": None}

    colors = np.tile([0, 200, 200], (len(observed_points_np), 1)).astype(np.uint8)
    viser.add_point_cloud(
        pointcloud=observed_points_np, colors=colors,
        name="/observation/pointcloud", point_size=0.003,
    )

    initial_pose = Pose(
        position=torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32),
        quaternion=torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32),
    )
    robot_frame = viser.add_control_frame("/robot/base", initial_pose, scale=0.15)
    robot_mesh_handle = viser.add_mesh(robot_trimesh, name="/robot/mesh")
    robot_mesh_handle.position = np.array([0.0, 0.0, 0.0])
    robot_mesh_handle.wxyz = np.array([1.0, 0.0, 0.0, 0.0])

    def update_mesh_pose(pose: Pose):
        pos = pose.position.squeeze().cpu().numpy()
        quat = pose.quaternion.squeeze().cpu().numpy()
        robot_frame.position = pos
        robot_frame.wxyz = quat
        robot_mesh_handle.position = pos
        robot_mesh_handle.wxyz = quat
        state["last_pose"] = pose

    def run_global_calibration():
        if state["is_calibrating"]:
            return
        state["is_calibrating"] = True
        try:
            print("\n[GLOBAL/ICP] Running pose detection...")
            result = icp_detector.detect_from_points(
                observed_points.to(device), config=joint_angles, initial_pose=None,
            )
            print(f"  Alignment error: {result.alignment_error * 1000:.2f} mm")
            print(f"  Iterations: {result.n_iterations}")
            update_mesh_pose(result.pose)
            print("  Mesh updated to calibrated pose")
        except Exception as e:
            print(f"  Calibration failed: {e}")
        finally:
            state["is_calibrating"] = False

    def run_local_calibration():
        if state["is_calibrating"]:
            return
        state["is_calibrating"] = True
        try:
            frame_pos = np.array(robot_frame.position)
            frame_quat = np.array(robot_frame.wxyz)
            init_pose = Pose(
                position=torch.tensor([frame_pos], dtype=torch.float32, device=device),
                quaternion=torch.tensor([frame_quat], dtype=torch.float32, device=device),
            )
            print("\n[LOCAL/SDF] Running from frame pose...")
            result = sdf_detector.detect_from_points(
                observed_points.to(device),
                config=joint_angles if state["js_changed"] else None,
                initial_pose=init_pose,
            )
            state["js_changed"] = False
            print(f"  Alignment error: {result.alignment_error * 1000:.2f} mm")
            print(f"  Iterations: {result.n_iterations}")
            print(f"  Confidence: {result.confidence:.2f}")
            print(f"  Compute time: {result.compute_time:.3f} s")
            update_mesh_pose(result.pose)
            print("  Mesh updated to calibrated pose")
        except Exception as e:
            print(f"  Calibration failed: {e}")
            import traceback
            traceback.print_exc()
        finally:
            state["is_calibrating"] = False

    def save_current_pose():
        if state["last_pose"] is None:
            print("  Nothing to save yet -- run Global or Local calibration first.")
            return
        save_pose(state["last_pose"], args.out)

    global_btn = viser._server.gui.add_button("Global Calibrate (ICP)", color="blue")
    global_btn.on_click(
        lambda _: threading.Thread(target=run_global_calibration, daemon=True).start()
    )

    local_btn = viser._server.gui.add_button("Local Calibrate (SDF)", color="green")
    local_btn.on_click(
        lambda _: threading.Thread(target=run_local_calibration, daemon=True).start()
    )

    save_btn = viser._server.gui.add_button("Save Pose", color="orange")
    save_btn.on_click(lambda _: save_current_pose())

    def sync_from_frame():
        robot_mesh_handle.position = np.array(robot_frame.position)
        robot_mesh_handle.wxyz = np.array(robot_frame.wxyz)
        state["last_pose"] = Pose(
            position=torch.tensor([robot_frame.position], dtype=torch.float32),
            quaternion=torch.tensor([robot_frame.wxyz], dtype=torch.float32),
        )

    @robot_frame.on_update
    def _(_):
        sync_from_frame()

    fine = {"applied": np.zeros(6)}
    fine_inputs = [
        viser._server.gui.add_number(label, 0.0, step=step)
        for label, step in (
            ("Fine x (m)", 0.001), ("Fine y (m)", 0.001), ("Fine z (m)", 0.001),
            ("Fine roll (deg)", 0.1), ("Fine pitch (deg)", 0.1), ("Fine yaw (deg)", 0.1),
        )
    ]

    def apply_fine(_):
        target = np.array([h.value for h in fine_inputs], dtype=float)
        delta = target - fine["applied"]
        fine["applied"] = target
        if not np.any(delta):
            return
        robot_frame.position = np.array(robot_frame.position) + delta[:3]
        q_inc = rpy_to_wxyz(*np.radians(delta[3:]))
        robot_frame.wxyz = quat_mul_wxyz(q_inc, np.array(robot_frame.wxyz))
        sync_from_frame()

    for h in fine_inputs:
        h.on_update(apply_fine)

    print("\n" + "=" * 60)
    print("INSTRUCTIONS:")
    print("  1. Open the Viser link above in your browser")
    print("  2. Click 'Global Calibrate (ICP)'")
    print("  3. Click 'Local Calibrate (SDF)' to refine")
    print("  4. Visually check the orange mesh overlays the cyan point cloud")
    print("  5. Click 'Save Pose'")
    print(f"  Output: {args.out}")
    print("=" * 60 + "\n")

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nShutting down...")


if __name__ == "__main__":
    main()
