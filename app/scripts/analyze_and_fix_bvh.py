#!/usr/bin/env python3
"""
Analyze BVH file and fix common issues:
1. Incorrect scaling
2. Wrong coordinate system
3. T-pose vs A-pose
"""

import sys
import argparse
import numpy as np
from pathlib import Path

# Add GMR to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "external" / "GMR"))

from general_motion_retargeting.utils.lafan_vendor.extract import read_bvh
import general_motion_retargeting.utils.lafan_vendor.utils as utils
from scipy.spatial.transform import Rotation as R


def analyze_bvh(bvh_file):
    """Analyze BVH file structure and data."""

    print(f"\n{'='*60}")
    print(f"Analyzing BVH: {bvh_file}")
    print(f"{'='*60}\n")

    anim = read_bvh(bvh_file)
    names = anim.bones

    print(f"[Basic Info]")
    print(f"Total joints: {len(names)}")
    print(f"Total frames: {anim.pos.shape[0]}")

    # Perform forward kinematics
    global_data = utils.quat_fk(anim.quats, anim.pos, anim.parents)

    # Try both with and without rotation transformation
    rotation_matrix = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])

    print(f"\n[Joint Hierarchy]")
    for i, name in enumerate(names[:20]):  # First 20 joints
        parent_idx = anim.parents[i]
        parent_name = names[parent_idx] if parent_idx >= 0 else "ROOT"
        print(f"  {name:20s} <- {parent_name}")

    # Analyze first frame (T-pose)
    frame_idx = 0
    print(f"\n[Frame {frame_idx} Analysis - NO rotation]")

    key_joints = {}
    for i, name in enumerate(names):
        global_pos_no_rot = global_data[1][frame_idx, i]  # Keep in original units

        if name.lower() in ['hip', 'hips', 'pelvis']:
            key_joints['hip'] = (name, global_pos_no_rot)
        elif name.lower() in ['head']:
            key_joints['head'] = (name, global_pos_no_rot)
        elif name.lower() in ['lfoot', 'leftfoot', 'l_foot']:
            key_joints['lfoot'] = (name, global_pos_no_rot)
        elif name.lower() in ['rfoot', 'rightfoot', 'r_foot']:
            key_joints['rfoot'] = (name, global_pos_no_rot)
        elif name.lower() in ['lhand', 'lefthand', 'l_hand']:
            key_joints['lhand'] = (name, global_pos_no_rot)
        elif name.lower() in ['rhand', 'righthand', 'r_hand']:
            key_joints['rhand'] = (name, global_pos_no_rot)

    for key, (name, pos) in key_joints.items():
        print(f"  {key:10s} ({name:15s}): {pos}")

    # Calculate dimensions
    if 'hip' in key_joints and 'head' in key_joints:
        height_raw = np.linalg.norm(key_joints['head'][1] - key_joints['hip'][1])
        print(f"\n  Hip-to-Head distance: {height_raw:.2f} units")

    if 'lhand' in key_joints and 'rhand' in key_joints:
        arm_span_raw = np.linalg.norm(key_joints['lhand'][1] - key_joints['rhand'][1])
        print(f"  Arm span: {arm_span_raw:.2f} units")

    if 'lfoot' in key_joints and 'hip' in key_joints:
        leg_length_raw = np.linalg.norm(key_joints['hip'][1] - key_joints['lfoot'][1])
        print(f"  Leg length: {leg_length_raw:.2f} units")

    # NOW with rotation
    print(f"\n[Frame {frame_idx} Analysis - WITH rotation transform]")

    key_joints_rot = {}
    for i, name in enumerate(names):
        global_pos_rot = global_data[1][frame_idx, i] @ rotation_matrix.T / 100.0  # Apply rotation + cm to m

        if name.lower() in ['hip', 'hips', 'pelvis']:
            key_joints_rot['hip'] = (name, global_pos_rot)
        elif name.lower() in ['head']:
            key_joints_rot['head'] = (name, global_pos_rot)
        elif name.lower() in ['lfoot', 'leftfoot', 'l_foot']:
            key_joints_rot['lfoot'] = (name, global_pos_rot)
        elif name.lower() in ['rfoot', 'rightfoot', 'r_foot']:
            key_joints_rot['rfoot'] = (name, global_pos_rot)

    for key, (name, pos) in key_joints_rot.items():
        print(f"  {key:10s} ({name:15s}): {pos}")

    if 'hip' in key_joints_rot and 'head' in key_joints_rot:
        height_m = key_joints_rot['head'][1][2] - key_joints_rot['lfoot'][1][2] if 'lfoot' in key_joints_rot else 1.75
        print(f"\n  Estimated height: {height_m:.3f} m")

    # Detect coordinate system
    print(f"\n[Coordinate System Detection]")
    if 'hip' in key_joints:
        hip_pos = key_joints['hip'][1]
        print(f"  Hip position (raw): {hip_pos}")
        print(f"  Dominant axis: {['X', 'Y', 'Z'][np.argmax(np.abs(hip_pos))]}")

        # Check which axis is up
        if 'head' in key_joints:
            head_pos = key_joints['head'][1]
            diff = head_pos - hip_pos
            up_axis = np.argmax(np.abs(diff))
            print(f"  Up axis (hip->head): {['X', 'Y', 'Z'][up_axis]} ({diff[up_axis]:.2f} units)")

    print(f"\n{'='*60}\n")

    return anim, names


def main():
    parser = argparse.ArgumentParser(description="Analyze BVH file")
    parser.add_argument("--bvh_file", required=True, help="Path to BVH file")

    args = parser.parse_args()

    analyze_bvh(args.bvh_file)


if __name__ == "__main__":
    main()
