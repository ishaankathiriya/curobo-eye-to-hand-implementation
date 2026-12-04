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
# ROBUST VARIANT (robot_pose_calibration_robust.py): same command line, same three buttons, same Save Pose /
# Fine x-y-z-roll-pitch-yaw controls as robot_pose_calibration.py. What changed, and why (measured on real captures):
#   * Global Calibrate: the stock ICP lands in a wrong basin on ~40 % of clicks (and on a top-down camera the right basin
#     is in only ~1 % of random starts, which its best-of-32-by-nearest-neighbour-error discards), and its error figure
#     cannot tell a good click from a bad one. Now: 240 cheap single-rotation ICP hypotheses, ranked by a trimmed fit
#     error, the best distinct ones refined with a robust fit that only listens to depth points within 10 cm, then
#     5 cm, of the arm (the table / background inside the bbox no longer pulls the model); the lowest trimmed error
#     wins, the best pose of all clicks is kept (a click can only improve), and the Status field says how much worse the
#     next-best DIFFERENT pose fits (a near-tie means the capture itself cannot decide: use another arm pose).
#   * Local Calibrate: the stock SDF stage ran with cuRobo's defaults (20 cm gate, Huber knee 10 cm) and barely moved
#     (0.00 mm in 7 of 8 test runs). Now: a Gauss-Newton fit (rotation about the arm's centroid, not about the camera
#     2 m away) with the 10 cm -> 5 cm gate schedule above; it never returns a pose that fits worse than the start.
#   * After every run the depth points are recoloured by distance to the model (green < 1 cm, yellow < 2 cm,
#     orange < 5 cm, grey = not the arm) and the terminal / the "Status" field print the inlier fractions.
# Needs cuRobo's warp distance kernel (a private cuRobo module); if a cuRobo update moves it, this file stops with a
# clear message and robot_pose_calibration.py still works.


from __future__ import annotations

import argparse
import contextlib
import io
import os
import threading
import time

import cv2
import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

from curobo.kinematics import Kinematics, KinematicsCfg
from curobo.perception import (
    DetectorCfg,
    PoseDetector,
    RobotMesh,
)
from curobo.types import DeviceCfg, Pose
from curobo.viewer import ViserVisualizer

try:
    import warp as wp
    from curobo._src.perception.pose_estimation.wp_mesh_sdf_alignment import (
        mesh_surface_distance_query_kernel,
    )
except Exception as _e:  # pragma: no cover - depends on the installed cuRobo
    raise SystemExit(
        f"robot_pose_calibration_robust.py needs cuRobo's warp distance kernel ({_e!r}). "
        "Use robot_pose_calibration.py instead."
    )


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


# Robust fitting of T_robot_to_cam (the pose of the robot base in the camera frame)
GATE_SCHEDULE = ((0.10, 0.02), (0.05, 0.01))  # (correspondence gate, Huber knee) in metres, coarse -> fine
RANK_CAP_M = 0.03        # residuals are capped here when ranking candidate poses (a trimmed fit error); 3 cm told the
                         # right pose from its rivals most evenly on the real captures (5 cm was too blunt)
MAX_STEP_T_M = 0.05      # one Gauss-Newton step never moves more than this ...
MAX_STEP_R_RAD = np.radians(5.0)  # ... or turns more than this


def T_from_pos_wxyz(position, wxyz) -> np.ndarray:
    w, x, y, z = [float(v) for v in wxyz]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    T[:3, 3] = np.asarray(position, dtype=float)
    return T


def pos_wxyz_from_T(T: np.ndarray):
    x, y, z, w = Rotation.from_matrix(T[:3, :3]).as_quat()
    q = np.array([w, x, y, z])
    if q[0] < 0:
        q = -q
    return T[:3, 3].copy(), q


class PoseFitter:
    """Fits the arm model (at the captured joint angles) to the depth points.

    Every observed point is compared with the nearest point of the model surface (cuRobo's own warp kernel, the same
    one its SDF stage uses). Only points within `gate` of the surface take part, with a Huber weight, so table /
    background points inside the bounding box do not pull the model; the gate shrinks 10 cm -> 5 cm.
    """

    def __init__(self, robot_mesh: RobotMesh, observed_points: torch.Tensor, device: str, n_fast: int = 15000):
        self.mesh = robot_mesh
        self.device = device
        self.pts = observed_points.to(device=device, dtype=torch.float32).contiguous()
        self.n = int(self.pts.shape[0])
        # the full cloud (final fits, statistics) and a random lighter subset (screening many candidates)
        self._full = self._point_set(self.pts)
        idx = torch.randperm(self.n, device=device)[: min(n_fast, self.n)]
        self._fast = self._point_set(self.pts[idx].contiguous())
        self.P = self._full["P"]
        samples, _ = robot_mesh.sample_surface_points(2000)
        self._S = samples.detach().cpu().numpy().astype(np.float64)
        self.best_global = None   # (trimmed error mm, pose) kept across Global clicks: each click can only improve it

    def _point_set(self, pts: torch.Tensor) -> dict:
        n = int(pts.shape[0])
        return {
            "pts": pts, "n": n, "P": pts.double().cpu().numpy(),
            "d": torch.zeros(n, dtype=torch.float32, device=self.device),
            "g": torch.zeros(n, 3, dtype=torch.float32, device=self.device),
            "v": torch.zeros(n, dtype=torch.int32, device=self.device),
        }

    def _query(self, T: np.ndarray, gate: float, fast: bool = False):
        """Unsigned distance of every observed point to the model surface at pose T (valid only within `gate`)."""
        ps = self._fast if fast else self._full
        pose = Pose.from_matrix(torch.tensor(T, dtype=torch.float32, device=self.device).unsqueeze(0))
        pos = pose.position.reshape(3).contiguous().float()
        quat = pose.quaternion.reshape(4).contiguous().float()
        torch.cuda.synchronize()
        ps["d"].zero_()
        ps["g"].zero_()
        ps["v"].zero_()
        wp.launch(
            kernel=mesh_surface_distance_query_kernel,
            dim=ps["n"],
            inputs=[
                wp.from_torch(ps["pts"], dtype=wp.vec3), ps["n"],
                wp.from_torch(pos, dtype=wp.float32), wp.from_torch(quat, dtype=wp.float32),
                self.mesh.mesh_id, gate, gate,
                wp.from_torch(ps["d"], dtype=wp.float32),
                wp.from_torch(ps["g"], dtype=wp.vec3),
                wp.from_torch(ps["v"], dtype=wp.int32),
            ],
            block_dim=256,
            device=self.mesh.device,
        )
        wp.synchronize()
        return (ps["d"].cpu().numpy().astype(np.float64),
                ps["g"].cpu().numpy().astype(np.float64),
                ps["v"].cpu().numpy() > 0)

    def capped_cost_mm(self, T: np.ndarray) -> float:
        """Trimmed fit error [mm]: mean over ALL points of min(distance to model, 3 cm). Lower = better."""
        d, _, v = self._query(T, RANK_CAP_M)
        return float(np.where(v, np.minimum(d, RANK_CAP_M), RANK_CAP_M).mean()) * 1000.0

    def stats(self, T: np.ndarray):
        """Fractions of the depth points within 1 / 2 / 5 cm of the model, and the median residual of the <5 cm ones."""
        d, _, v = self._query(T, 0.2)
        d = np.where(v, d, np.inf)
        near = d[d < 0.05]
        out = {
            "in1": float((d < 0.01).mean()), "in2": float((d < 0.02).mean()), "in5": float((d < 0.05).mean()),
            "med_mm": float(np.median(near)) * 1000.0 if near.size else float("nan"),
        }
        return out, d

    def displacement_mm(self, T_a: np.ndarray, T_b: np.ndarray) -> float:
        """RMS distance between the model surface placed by T_a and by T_b."""
        A = self._S @ T_a[:3, :3].T + T_a[:3, 3]
        B = self._S @ T_b[:3, :3].T + T_b[:3, 3]
        return float(np.sqrt(((A - B) ** 2).sum(1).mean())) * 1000.0

    def refine(self, T: np.ndarray, schedule=GATE_SCHEDULE, iters: int = 60, lam: float = 1e-6, fast: bool = False):
        """Gauss-Newton on the gated Huber distance cost. Returns (pose, improved); never worse than the input.
        fast=True fits on the lighter point subset (the "worse than the input" check still uses the full cloud)."""
        T0 = T.copy()
        cost0 = self.capped_cost_mm(T0)
        T = T0.copy()
        Pm = self._fast["P"] if fast else self.P
        for gate, huber in schedule:
            for _ in range(iters):
                d, g, v = self._query(T, gate, fast=fast)
                if int(v.sum()) < 50:
                    break
                p, r, gg = Pm[v], d[v], g[v]
                c = p.mean(0)  # rotate about the centroid of the explained points, not about the camera
                w = np.where(r < huber, 1.0, huber / np.maximum(r, 1e-9))
                J = np.hstack([gg, np.cross(p - c, gg)])
                Jw = J * w[:, None]
                delta = -np.linalg.solve(Jw.T @ J + lam * np.eye(6), Jw.T @ r)
                dt, om = delta[:3], delta[3:]
                s = max(np.linalg.norm(dt) / MAX_STEP_T_M, np.linalg.norm(om) / MAX_STEP_R_RAD, 1.0)
                dt, om = dt / s, om / s
                Rw = Rotation.from_rotvec(om).as_matrix()
                U = np.eye(4)
                U[:3, :3] = Rw
                U[:3, 3] = c - Rw @ c + dt
                T = U @ T
                T[:3, :3] = Rotation.from_matrix(T[:3, :3]).as_matrix()  # keep it a proper rotation
                if np.linalg.norm(dt) < 1e-5 and np.linalg.norm(om) < 1e-5:
                    break
        if self.capped_cost_mm(T) > cost0:
            return T0, False
        return T, True

    def global_search(self, icp_single, joint_angles, n_hyp=240, n_refine=10, n_polish=3, basin_mm=30.0, log=print):
        """Find the arm's pose in the camera frame with no initial guess.

        1. n_hyp cheap hypotheses: `icp_single` is a PoseDetector with ONE random rotation per call (the stock detector
           keeps only the best of 32 by a one-sided nearest-neighbour error that table points can fool, and on a
           top-down camera the right basin is in only ~1 % of random starts, so it was usually thrown away).
        2. rank them by the trimmed error; refine the best n_refine distinct ones on the light point subset;
        3. polish the best n_polish on the full cloud; the lowest trimmed error wins.
        The best pose of all clicks so far is kept, so repeated clicks can only improve. Returns (pose, info)."""
        hyps = []
        for _ in range(n_hyp):
            with contextlib.redirect_stdout(io.StringIO()):  # the detector prints a block per call
                res = icp_single.detect_from_points(self.pts, config=joint_angles, initial_pose=None)
            T = res.pose.get_matrix().squeeze(0).detach().cpu().numpy().astype(np.float64)
            hyps.append((self.capped_cost_mm(T), T))
        hyps.sort(key=lambda h: h[0])
        picked = []
        for cost, T in hyps:
            if len(picked) >= n_refine:
                break
            if all(self.displacement_mm(T, Tp) > 20.0 for _, Tp in picked):   # one candidate per rough location
                picked.append((cost, T))
        refined = []
        for cost, T in picked:
            Tr, _ = self.refine(T, fast=True)
            refined.append((self.capped_cost_mm(Tr), Tr))
        refined.sort(key=lambda h: h[0])
        polished = []
        for _, Tr in refined[:n_polish]:
            Tp, _ = self.refine(Tr)
            polished.append((self.capped_cost_mm(Tp), Tp))
        pool = polished + refined[n_polish:]
        if self.best_global is not None:
            pool.append(self.best_global)
        pool.sort(key=lambda h: h[0])
        best_cost, best_T = pool[0]
        self.best_global = (best_cost, best_T)
        in_basin = sum(1 for _, Tr in refined if self.displacement_mm(best_T, Tr) < basin_mm)
        rivals = [c for c, Tr in pool if self.displacement_mm(best_T, Tr) >= basin_mm]
        gap = (min(rivals) - best_cost) if rivals else float("inf")
        log(f"  {n_hyp} hypotheses -> {len(picked)} refined; trimmed error of the refined candidates (mm): "
            f"{[round(c, 2) for c, _ in refined]}")
        return best_T, {"n_hyp": n_hyp, "n_refined": len(refined), "in_basin": in_basin,
                        "cost_mm": best_cost, "gap_mm": gap}


def main():
    parser = argparse.ArgumentParser(description="Eye-to-Hand Calibration (robust ICP + gated fit, cuRoboV2)")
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
    np.random.seed(0)        # a session is reproducible; successive clicks still draw new starts
    torch.manual_seed(0)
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
        tuple(bbox_min.tolist()), tuple(bbox_max.tolist()), device, max_points=60000,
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
        n_rotation_samples=1,   # one random rotation per call; global_search makes many calls and keeps ALL results
        n_iterations_fine=1,    # the fine ICP stage is replaced by PoseFitter.refine
        device_cfg=DeviceCfg(device=torch.device(device)),
    )
    icp_detector = PoseDetector(robot_mesh, icp_config)
    fitter = PoseFitter(robot_mesh, observed_points, device)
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
    cloud_handle = viser.add_point_cloud(
        pointcloud=observed_points_np, colors=colors,
        name="/observation/pointcloud", point_size=0.003,
    )
    status_box = None
    try:
        status_box = viser._server.gui.add_text("Status", "click Global Calibrate", disabled=True)
    except Exception:
        pass

    def set_status(text: str):
        print(f"  >> {text}")
        if status_box is not None:
            try:
                status_box.value = text
            except Exception:
                pass

    def report_fit(T: np.ndarray, label: str):
        """Recolour the depth points by distance to the model and print the inlier fractions."""
        s, d = fitter.stats(T)
        col = np.full((len(d), 3), 170, dtype=np.uint8)           # grey: not the arm
        col[d < 0.05] = (255, 165, 0)                              # orange: within 5 cm
        col[d < 0.02] = (255, 255, 0)                              # yellow: within 2 cm
        col[d < 0.01] = (0, 200, 0)                                # green: within 1 cm
        try:
            cloud_handle.colors = col
        except Exception:
            pass
        print(f"  Fit ({label}): {s['in1']*100:.1f} % of the depth points within 1 cm of the model, "
              f"{s['in2']*100:.1f} % within 2 cm, {s['in5']*100:.1f} % within 5 cm; "
              f"median residual of the <5 cm points {s['med_mm']:.1f} mm")
        return s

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
            print("\n[GLOBAL] many ICP hypotheses -> best ones refined with the 10 cm -> 5 cm gated fit...")
            t0 = time.time()
            T, info = fitter.global_search(icp_detector, joint_angles)
            pos, wxyz = pos_wxyz_from_T(T)
            update_mesh_pose(Pose(
                position=torch.tensor([pos], dtype=torch.float32),
                quaternion=torch.tensor([wxyz], dtype=torch.float32),
            ))
            s = report_fit(T, "global")
            gap = info["gap_mm"]
            print(f"  {time.time() - t0:.1f} s; best trimmed error {info['cost_mm']:.2f} mm, "
                  f"{info['in_basin']}/{info['n_refined']} refined candidates in the same place; "
                  f"next-best different pose is " + ("none" if gap == float("inf") else f"{gap:.2f} mm worse"))
            if gap >= 0.5:
                verdict = f"GLOBAL OK (next-best different pose {gap:.1f} mm worse)"
            else:
                verdict = "AMBIGUOUS: another pose fits almost as well - click Global again and compare"
            if s["in5"] < 0.15:
                verdict += "; few points near the arm - tighten the bounding box"
            set_status(f"{verdict}; {s['in2']*100:.0f} % of points within 2 cm, median {s['med_mm']:.1f} mm")
        except Exception as e:
            print(f"  Calibration failed: {e}")
            import traceback
            traceback.print_exc()
        finally:
            state["is_calibrating"] = False

    def run_local_calibration():
        if state["is_calibrating"]:
            return
        state["is_calibrating"] = True
        try:
            T0 = T_from_pos_wxyz(robot_frame.position, robot_frame.wxyz)   # incl. any hand nudges
            print("\n[LOCAL] gated Gauss-Newton fit from the current frame pose...")
            t0 = time.time()
            before = fitter.capped_cost_mm(T0)
            T, improved = fitter.refine(T0)
            pos, wxyz = pos_wxyz_from_T(T)
            update_mesh_pose(Pose(
                position=torch.tensor([pos], dtype=torch.float32),
                quaternion=torch.tensor([wxyz], dtype=torch.float32),
            ))
            s = report_fit(T, "local")
            after = fitter.capped_cost_mm(T)
            moved = fitter.displacement_mm(T0, T)
            print(f"  Trimmed error {before:.2f} -> {after:.2f} mm, model moved {moved:.1f} mm (RMS) "
                  f"in {time.time() - t0:.1f} s")
            if not improved:
                set_status("LOCAL: no better fit found, pose kept as it was")
            else:
                set_status(f"LOCAL: moved {moved:.1f} mm; {s['in2']*100:.0f} % of points within 2 cm, "
                           f"median {s['med_mm']:.1f} mm")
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
    print("  2. Click 'Global Calibrate (ICP)' (~20-40 s; each click keeps the best pose found so far, and the")
    print("     Status field says whether another pose fits almost as well)")
    print("  3. Click 'Local Calibrate (SDF)' to refine (also after nudging the model by hand)")
    print("  4. Check the orange mesh overlays the point cloud: green/yellow points are explained by the arm,")
    print("     grey points are table/background; large orange/grey patches ON the arm mean it is still off")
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
