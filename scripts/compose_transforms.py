#!/usr/bin/env python3
"""Compose calibrated transforms for multi-robot / multi-frame setups.

Two independent uses, both built on the same SE(3) composition math:

1. robot-to-robot:
   Given two robots calibrated against the SAME camera frame
   (T_cam_to_robot_a.yml, T_cam_to_robot_b.yml), compute robot_b's pose
   directly in robot_a's frame. Useful for publishing a single combined TF
   tree rooted at one robot, with a second robot and the camera as branches.

       T_robot_b_to_robot_a = T_cam_to_robot_a @ inv(T_cam_to_robot_b)

2. retarget-camera-frame:
   Given a calibrated T_cam_to_robot.yml (relative to some camera frame,
   e.g. an RGB optical frame) and a LIVE TF reading of that frame's own
   internal offset to a different frame on the same physical camera (e.g.
   its driver's root link), compute a new T_cam_to_robot relative to that
   other frame -- so the camera driver's own internal TF tree can stay
   intact with a single parent, instead of double-parenting a frame deep
   inside it.

Both operations expect YAML files in the format written by
robot_pose_calibration.py's save_pose(), specifically the T_cam_to_robot
block (position + quaternion in ROS [x, y, z, w] order).

Usage:
    # 1. Robot-to-robot
    python3 compose_transforms.py robot-to-robot \
        --pose-a cam_to_robot_a.yml --pose-b cam_to_robot_b.yml \
        --frame-a robot_a_base --frame-b robot_b_base

    # 2. Retarget to a different camera-internal frame (needs ROS + live TF)
    python3 compose_transforms.py retarget-camera-frame \
        --pose cam_to_robot.yml \
        --camera-child-frame camera_color_optical_frame \
        --camera-parent-frame camera_link \
        --robot-frame robot_base
"""
import argparse

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


def load_pose_yaml(path: str):
    with open(path) as f:
        data = yaml.safe_load(f)
    block = data["T_cam_to_robot"] if "T_cam_to_robot" in data else data
    t = np.array(block["position"])
    q_xyzw = np.array(block["quaternion"])  # ROS order, as written by robot_pose_calibration.py
    return t, q_xyzw


def make_homogeneous(t, q_xyzw):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(q_xyzw).as_matrix()
    T[:3, 3] = t
    return T


def decompose(T):
    return T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat()  # xyzw


def print_publish_cmd(t, q, parent, child):
    print("ros2 run tf2_ros static_transform_publisher \\")
    print(f"    --x {t[0]} --y {t[1]} --z {t[2]} \\")
    print(f"    --qx {q[0]} --qy {q[1]} --qz {q[2]} --qw {q[3]} \\")
    print(f"    --frame-id {parent} --child-frame-id {child}")


def cmd_robot_to_robot(args):
    t_a, q_a = load_pose_yaml(args.pose_a)
    t_b, q_b = load_pose_yaml(args.pose_b)

    T_cam_a = make_homogeneous(t_a, q_a)
    T_cam_b = make_homogeneous(t_b, q_b)

    T_b_to_a = T_cam_a @ np.linalg.inv(T_cam_b)
    t, q = decompose(T_b_to_a)

    print(f"T_{args.frame_b}_to_{args.frame_a}:")
    print(f"  translation: {t.tolist()}")
    print(f"  quaternion (xyzw): {q.tolist()}")
    print()
    print("Publish command (parent = robot A's frame, child = robot B's frame):")
    print_publish_cmd(t, q, args.frame_a, args.frame_b)


def cmd_retarget_camera_frame(args):
    import time

    import rclpy
    from rclpy.node import Node
    from tf2_ros import Buffer, TransformListener

    t_cam, q_cam = load_pose_yaml(args.pose)
    T_cam_robot = make_homogeneous(t_cam, q_cam)

    rclpy.init()
    node = Node("compose_transforms_retarget")
    buffer = Buffer()
    TransformListener(buffer, node)

    print(f"Waiting for {args.camera_parent_frame} -> {args.camera_child_frame} TF...")
    tf_msg = None
    deadline = time.time() + 10.0
    while rclpy.ok() and time.time() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        if buffer.can_transform(args.camera_parent_frame, args.camera_child_frame, rclpy.time.Time()):
            tf_msg = buffer.lookup_transform(
                args.camera_parent_frame, args.camera_child_frame, rclpy.time.Time()
            )
            break

    if tf_msg is None:
        print(f"ERROR: could not get {args.camera_parent_frame} -> "
              f"{args.camera_child_frame} within 10s. Is the camera driver running?")
        rclpy.shutdown()
        return

    tr = tf_msg.transform.translation
    rot = tf_msg.transform.rotation
    T_parent_child = make_homogeneous(
        np.array([tr.x, tr.y, tr.z]), np.array([rot.x, rot.y, rot.z, rot.w])
    )

    # T_robot_frame_to_camera_parent = T_cam_robot (child->robot) @ inv(parent->child)
    T_result = T_cam_robot @ np.linalg.inv(T_parent_child)
    t, q = decompose(T_result)

    print(f"\n{args.robot_frame} -> {args.camera_parent_frame}:")
    print(f"  translation: {t.tolist()}")
    print(f"  quaternion (xyzw): {q.tolist()}")
    print()
    print("Publish command:")
    print_publish_cmd(t, q, args.robot_frame, args.camera_parent_frame)

    rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("robot-to-robot", help="Compose two cam->robot poses into a robot-to-robot transform")
    p1.add_argument("--pose-a", required=True, help="cam_to_robot_a.yml")
    p1.add_argument("--pose-b", required=True, help="cam_to_robot_b.yml")
    p1.add_argument("--frame-a", required=True, help="Robot A's base frame name")
    p1.add_argument("--frame-b", required=True, help="Robot B's base frame name")
    p1.set_defaults(func=cmd_robot_to_robot)

    p2 = sub.add_parser("retarget-camera-frame", help="Re-express a calibration relative to a different camera-internal frame")
    p2.add_argument("--pose", required=True, help="cam_to_robot.yml, calibrated against --camera-child-frame")
    p2.add_argument("--camera-child-frame", required=True, help="Frame the calibration was done against")
    p2.add_argument("--camera-parent-frame", required=True, help="Frame you want the transform relative to instead")
    p2.add_argument("--robot-frame", required=True, help="Robot's base frame name")
    p2.set_defaults(func=cmd_retarget_camera_frame)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
