#!/usr/bin/env python3
"""Interactively define a camera-frame bounding box for eye-to-hand calibration.

Loads the FULL depth-derived point cloud (uncropped), shows it in Viser, and
gives you six sliders (x_min/x_max, y_min/y_max, z_min/z_max). As you drag
them, points inside the current box turn green, points outside turn gray,
and a wireframe box is drawn showing the exact region. Click "Confirm" to
save bbox.yaml into the capture directory.

Usage:
    python3 define_bounding_box.py --capture-dir ./calib_capture --port 8080

Then in robot_pose_calibration_fr3.py, point --capture-dir at the same
directory -- it will pick up bbox.yaml automatically instead of requiring
--bbox-min/--bbox-max on the command line (falls back to those flags, or to
the full cloud extent, if bbox.yaml isn't present).
"""
import argparse
import os

import cv2
import numpy as np
import viser
import yaml

GREEN = np.array([80, 220, 100], dtype=np.uint8)
GRAY = np.array([130, 130, 130], dtype=np.uint8)
BOX_COLOR = (255, 210, 0)


def load_full_pointcloud(depth_path: str, camera_info_path: str, max_points: int = 60000):
    with open(camera_info_path) as f:
        intr = yaml.safe_load(f)
    fx, fy, cx, cy = intr["fx"], intr["fy"], intr["cx"], intr["cy"]

    depth_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depth_raw is None:
        raise FileNotFoundError(f"Could not read depth image: {depth_path}")
    is_millimeters = depth_raw.dtype != np.float32
    depth = depth_raw.astype(np.float32)
    if is_millimeters:
        depth = depth / 1000.0

    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = (depth > 0.05) & (depth < 5.0)

    z = depth[valid]
    x = (us[valid] - cx) * z / fx
    y = (vs[valid] - cy) * z / fy
    points = np.stack([x, y, z], axis=-1)

    if len(points) > max_points:
        idx = np.random.choice(len(points), max_points, replace=False)
        points = points[idx]

    return points


def main():
    parser = argparse.ArgumentParser(description="Interactive bounding box definition for calibration")
    parser.add_argument("--capture-dir", required=True, help="dir from capture_calibration_data.py")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    depth_path = os.path.join(args.capture_dir, "depth.png")
    camera_info_path = os.path.join(args.capture_dir, "camera_info.yaml")
    bbox_out_path = os.path.join(args.capture_dir, "bbox.yaml")

    print(f"Loading full point cloud from {depth_path}...")
    points = load_full_pointcloud(depth_path, camera_info_path)
    print(f"  Loaded {len(points)} points (subsampled for display)")

    p_min = points.min(axis=0)
    p_max = points.max(axis=0)
    print(f"  Cloud extent: min={p_min.tolist()}, max={p_max.tolist()}")

    server = viser.ViserServer(port=args.port)
    print(f"\nViser running at http://localhost:{args.port}")

    pc_name = "/crop_preview/pointcloud"
    box_name = "/crop_preview/box"

    def render(bmin, bmax):
        mask = np.all((points >= bmin) & (points <= bmax), axis=-1)
        colors = np.where(mask[:, None], GREEN, GRAY)
        server.scene.add_point_cloud(
            pc_name, points=points, colors=colors, point_size=0.004,
        )
        dims = np.maximum(bmax - bmin, 1e-4)
        center = (bmin + bmax) / 2.0
        server.scene.add_box(
            box_name, color=BOX_COLOR, dimensions=tuple(dims.tolist()),
            position=tuple(center.tolist()), wireframe=True,
        )
        return int(mask.sum())

    
    step = 0.01
    s_xmin = server.gui.add_slider("X min", float(p_min[0]), float(p_max[0]), step, float(p_min[0]))
    s_xmax = server.gui.add_slider("X max", float(p_min[0]), float(p_max[0]), step, float(p_max[0]))
    s_ymin = server.gui.add_slider("Y min", float(p_min[1]), float(p_max[1]), step, float(p_min[1]))
    s_ymax = server.gui.add_slider("Y max", float(p_min[1]), float(p_max[1]), step, float(p_max[1]))
    s_zmin = server.gui.add_slider("Z min", float(p_min[2]), float(p_max[2]), step, float(p_min[2]))
    s_zmax = server.gui.add_slider("Z max", float(p_min[2]), float(p_max[2]), step, float(p_max[2]))
    sliders = [s_xmin, s_xmax, s_ymin, s_ymax, s_zmin, s_zmax]

    def current_bounds():
        bmin = np.array([s_xmin.value, s_ymin.value, s_zmin.value])
        bmax = np.array([s_xmax.value, s_ymax.value, s_zmax.value])
        return bmin, bmax

    def on_slider_change(_):
        bmin, bmax = current_bounds()
        n_inside = render(bmin, bmax)
        print(f"  Points inside box: {n_inside} / {len(points)} "
              f"({100 * n_inside / len(points):.1f}%)")

    for s in sliders:
        s.on_update(on_slider_change)

    confirm_btn = server.gui.add_button("Confirm Bounding Box")

    def on_confirm(_):
        bmin, bmax = current_bounds()
        n_inside = int(np.all((points >= bmin) & (points <= bmax), axis=-1).sum())
        data = {
            "bbox_min": bmin.tolist(),
            "bbox_max": bmax.tolist(),
            "note": "Camera-frame axis-aligned crop box, defined interactively via define_bounding_box.py",
            "points_inside_at_definition_time": n_inside,
        }
        with open(bbox_out_path, "w") as f:
            yaml.safe_dump(data, f)
        print(f"\nSaved bbox to {bbox_out_path}")
        print(f"  bbox_min: {bmin.tolist()}")
        print(f"  bbox_max: {bmax.tolist()}")
        print("  You can now run robot_pose_calibration_fr3.py with --capture-dir "
              "pointing at this same directory.")

    confirm_btn.on_click(on_confirm)

    
    render(p_min, p_max)

    print("\nAdjust the sliders in the browser to tighten the box around the "
          "robot only, then click 'Confirm Bounding Box'.")
    print("Press Ctrl+C here to exit once done.\n")

    try:
        while True:
            import time
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nExiting.")


if __name__ == "__main__":
    main()
