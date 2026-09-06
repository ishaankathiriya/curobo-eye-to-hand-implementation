#!/usr/bin/env python3
"""ROS 2 capture script for eye-to-hand calibration data.

Run this with your SYSTEM ROS 2 Python (sourced normally), NOT inside a
cuRobo venv -- it only needs rclpy/cv_bridge, not curobo/torch. Calibration
itself (robot_pose_calibration.py) needs the opposite: torch/curobo, not
necessarily ROS. Keeping these as separate processes avoids a numpy version
conflict between cuRobo's dependencies and cv_bridge's compiled bindings.


Usage:
    source /opt/ros/<distro>/setup.bash
    source ~/<your_robot_ws>/install/setup.bash
    python3 capture_calibration_data.py \
        --depth-topic /camera/camera/aligned_depth_to_color/image_raw \
        --camera-info-topic /camera/camera/aligned_depth_to_color/camera_info \
        --joint-states-topic /joint_states \
        --joint-names joint1 joint2 joint3 joint4 joint5 joint6 \
        --out-dir ./calib_capture

IMPORTANT:
  - Capture with the arm fully STATIC and visible to the camera.
  - Use the depth image ALIGNED to the color frame (aligned_depth_to_color)
    so the intrinsics you save actually match the depth pixels -- using
    raw depth-sensor intrinsics with a color-aligned image (or vice versa)
    silently produces a wrong point cloud with no error.
  - --joint-names must be given in the exact order your robot config
    (robot.yml) expects. Values are matched by NAME from the incoming
    JointState message, not by array position, so the physical order the
    driver publishes them in does not matter -- only this list's order does.
"""
import argparse
import os

import cv2
import numpy as np
import rclpy
import yaml
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, JointState


class CaptureNode(Node):
    def __init__(self, args):
        super().__init__("calibration_capture")
        self.args = args
        self.bridge = CvBridge()
        self.done = False

        self.latest_depth = None
        self.latest_info = None
        self.latest_joint = None

        
        sensor_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.create_subscription(Image, args.depth_topic, self._on_depth, sensor_qos)
        self.create_subscription(CameraInfo, args.camera_info_topic, self._on_info, sensor_qos)
        # joint_states is typically reliable (default) -- leave QoS as-is.
        self.create_subscription(JointState, args.joint_states_topic, self._on_joint, 10)

        self.get_logger().info(
            "Waiting for depth + camera_info + joint_states to each arrive "
            "at least once... (make sure the arm is static and visible)"
        )
        self.status_timer = self.create_timer(2.0, self._print_status)

    def _print_status(self):
        if self.done:
            return
        got = lambda x: "OK" if x is not None else "waiting..."
        self.get_logger().info(
            f"  depth: {got(self.latest_depth)}   "
            f"camera_info: {got(self.latest_info)}   "
            f"joint_states: {got(self.latest_joint)}"
        )

    def _on_depth(self, msg):
        self.latest_depth = msg
        self._maybe_capture()

    def _on_info(self, msg):
        self.latest_info = msg
        self._maybe_capture()

    def _on_joint(self, msg):
        self.latest_joint = msg
        self._maybe_capture()

    def _maybe_capture(self):
        if self.done:
            return
        if self.latest_depth is None or self.latest_info is None or self.latest_joint is None:
            return
        self.done = True
        self._save_capture(self.latest_depth, self.latest_info, self.latest_joint)

    def _save_capture(self, depth_msg, info_msg, joint_msg):
        os.makedirs(self.args.out_dir, exist_ok=True)

        depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
        depth_path = os.path.join(self.args.out_dir, "depth.png")
        cv2.imwrite(depth_path, depth)
        self.get_logger().info(
            f"Saved depth frame: {depth_path} (dtype={depth.dtype}, shape={depth.shape})"
        )

        fx, fy = info_msg.k[0], info_msg.k[4]
        cx, cy = info_msg.k[2], info_msg.k[5]
        intrinsics = {
            "fx": float(fx), "fy": float(fy), "cx": float(cx), "cy": float(cy),
            "width": info_msg.width, "height": info_msg.height,
        }
        intr_path = os.path.join(self.args.out_dir, "camera_info.yaml")
        with open(intr_path, "w") as f:
            yaml.safe_dump(intrinsics, f)
        self.get_logger().info(f"Saved intrinsics: {intr_path} -> {intrinsics}")

        name_to_pos = dict(zip(joint_msg.name, joint_msg.position))
        try:
            joint_positions = [name_to_pos[n] for n in self.args.joint_names]
        except KeyError as e:
            self.get_logger().error(
                f"Joint name {e} not found in /joint_states message. "
                f"Available names were: {joint_msg.name}. "
                "Fix --joint-names to match these exactly."
            )
            rclpy.shutdown()
            return

        joint_path = os.path.join(self.args.out_dir, "joint_state.yaml")
        with open(joint_path, "w") as f:
            yaml.safe_dump(
                {"joint_names": self.args.joint_names, "joint_positions": joint_positions}, f
            )
        self.get_logger().info(f"Saved joint state: {joint_path} -> {joint_positions}")
        self.get_logger().info("Capture complete. Shutting down.")
        rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description="Capture calibration data (depth + intrinsics + joints)")
    parser.add_argument("--depth-topic", default="/camera/camera/aligned_depth_to_color/image_raw")
    parser.add_argument("--camera-info-topic", default="/camera/camera/aligned_depth_to_color/camera_info")
    parser.add_argument("--joint-states-topic", default="/joint_states")
    parser.add_argument("--joint-names", nargs="+", required=True,
                         help="Joint names in the exact order your robot.yml expects, "
                              "e.g. --joint-names joint1 joint2 joint3 joint4 joint5 joint6")
    parser.add_argument("--out-dir", default="./calib_capture")
    args = parser.parse_args()

    rclpy.init()
    node = CaptureNode(args)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass


if __name__ == "__main__":
    main()
