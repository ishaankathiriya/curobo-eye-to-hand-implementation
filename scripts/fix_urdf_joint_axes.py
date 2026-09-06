#!/usr/bin/env python3
"""Fix non-axis-aligned joint <axis> tags in a URDF.

cuRobo's JointType only supports joints whose rotation/translation axis is
exactly aligned to a signed unit vector (+-X, +-Y, +-Z) in the child link's
local frame. Some URDFs (e.g. exported from SolidWorks) have joints whose
mechanical axis is genuinely not aligned to that link's chosen local frame
(e.g. axis="0.5 0.86603 0" -- a real 60-degree-offset axis, not numerical
noise).

This script does NOT change the robot's physical kinematics. It re-chooses
the child link's local frame convention so the axis becomes exactly aligned,
and propagates the compensating inverse rotation to everything defined
relative to that child link (inertial origin, visual origins, collision
origins, and any joint that has this link as its parent), so the resulting
robot is physically identical -- just re-expressed in axis-aligned local
frames.

Math (see conversation for full derivation):
  Let R be a rotation whose first column equals the (normalized) original
  axis vector, expressed in the child's OLD local frame.
  - New joint origin:      T_new = T_old_joint_origin @ R      (right-mult)
  - New joint axis:        exactly (1, 0, 0)
  - New child-relative origins (inertial/visual/collision/child-joints):
                            T_new = R.T @ T_old                (left-mult)

Usage:
    python3 fix_urdf_joint_axes.py input.urdf output.urdf
"""
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

UNIT_AXES = [
    np.array([1, 0, 0]), np.array([-1, 0, 0]),
    np.array([0, 1, 0]), np.array([0, -1, 0]),
    np.array([0, 0, 1]), np.array([0, 0, -1]),
]


def parse_xyz(s):
    return np.array([float(v) for v in s.split()])


def fmt_xyz(v):
    return " ".join(f"{x:.10g}" for x in v)


def rpy_to_matrix(rpy):
    return Rotation.from_euler("xyz", rpy).as_matrix()


def matrix_to_rpy(R):
    return Rotation.from_matrix(R).as_euler("xyz")


def get_origin(elem):
    """Read an <origin rpy="" xyz=""/> child, defaulting to identity if absent."""
    origin = elem.find("origin")
    if origin is None:
        return np.eye(3), np.zeros(3), None
    rpy = parse_xyz(origin.get("rpy", "0 0 0"))
    xyz = parse_xyz(origin.get("xyz", "0 0 0"))
    return rpy_to_matrix(rpy), xyz, origin


def set_origin(elem, R, t, existing_origin_tag):
    rpy = matrix_to_rpy(R)
    if existing_origin_tag is None:
        existing_origin_tag = ET.SubElement(elem, "origin")
    existing_origin_tag.set("rpy", fmt_xyz(rpy))
    existing_origin_tag.set("xyz", fmt_xyz(t))


def is_axis_aligned(axis, tol=1e-6):
    a = axis / np.linalg.norm(axis)
    return any(np.linalg.norm(a - u) < tol for u in UNIT_AXES)


def build_alignment_rotation(axis):
    """Orthonormal R whose first column is the normalized axis vector."""
    a = axis / np.linalg.norm(axis)
    tmp = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(a, tmp)) > 0.9:
        tmp = np.array([0.0, 1.0, 0.0])
    e2 = np.cross(a, tmp)
    e2 /= np.linalg.norm(e2)
    e3 = np.cross(a, e2)
    R = np.column_stack([a, e2, e3])
    return R


def fix_urdf(in_path, out_path):
    tree = ET.parse(in_path)
    root = tree.getroot()

    links_by_name = {link.get("name"): link for link in root.findall("link")}
    joints = root.findall("joint")

    # child_link -> joint elements whose parent is that link (need R^-1 applied too)
    child_joints_by_parent = {}
    for j in joints:
        parent = j.find("parent")
        if parent is not None:
            child_joints_by_parent.setdefault(parent.get("link"), []).append(j)

    fixed_count = 0
    for joint in joints:
        axis_elem = joint.find("axis")
        if axis_elem is None:
            continue
        axis = parse_xyz(axis_elem.get("xyz"))
        if is_axis_aligned(axis):
            continue

        joint_name = joint.get("name")
        child_elem = joint.find("child")
        child_link_name = child_elem.get("link")
        print(f"Fixing joint '{joint_name}' (axis {axis.tolist()}), "
              f"child link '{child_link_name}'")

        R = build_alignment_rotation(axis)

        # 1. Update this joint's own origin: T_new = T_old @ R
        old_R, old_t, origin_tag = get_origin(joint)
        new_R = old_R @ R
        set_origin(joint, new_R, old_t, origin_tag)  # translation unchanged

        # 2. Update this joint's axis to exact (1, 0, 0)
        axis_elem.set("xyz", "1 0 0")

        # 3. Propagate R^-1 to everything defined in the child link's frame
        R_inv = R.T
        child_link = links_by_name[child_link_name]

        for tag in ["inertial", "visual", "collision"]:
            for sub in child_link.findall(tag):
                sub_R, sub_t, sub_origin_tag = get_origin(sub)
                new_sub_R = R_inv @ sub_R
                new_sub_t = R_inv @ sub_t
                set_origin(sub, new_sub_R, new_sub_t, sub_origin_tag)

        # 4. Propagate R^-1 to any joint whose parent is this child link
        for child_joint in child_joints_by_parent.get(child_link_name, []):
            cj_R, cj_t, cj_origin_tag = get_origin(child_joint)
            new_cj_R = R_inv @ cj_R
            new_cj_t = R_inv @ cj_t
            set_origin(child_joint, new_cj_R, new_cj_t, cj_origin_tag)

        fixed_count += 1

    if fixed_count == 0:
        print("No non-axis-aligned joints found -- URDF unchanged.")
    else:
        print(f"\nFixed {fixed_count} joint(s). Writing to {out_path}")

    tree.write(out_path, xml_declaration=True, encoding="unicode")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python3 fix_urdf_joint_axes.py input.urdf output.urdf")
        sys.exit(1)
    fix_urdf(sys.argv[1], sys.argv[2])
