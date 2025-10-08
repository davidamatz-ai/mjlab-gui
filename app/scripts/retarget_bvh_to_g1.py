#!/usr/bin/env python3
"""
Retarget generic BVH files to Unitree G1 robot using GMR.

This script handles BVH files with different joint naming conventions
by creating appropriate mappings for the GMR retargeting system.
"""

import sys
import argparse
import pathlib
import time
import os
import numpy as np
import pickle
from tqdm import tqdm
from rich import print

# Add GMR to path
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent / "external" / "GMR"))

from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting import RobotMotionViewer
from general_motion_retargeting.utils.lafan_vendor.extract import read_bvh
import general_motion_retargeting.utils.lafan_vendor.utils as utils
from scipy.spatial.transform import Rotation as R


def create_joint_mapping(bvh_joints):
    """
    Create a mapping from custom BVH joint names to GMR expected names.

    Returns dict mapping GMR names -> BVH names
    """
    # Common naming patterns
    mappings = {
        # Standard LAFAN1 names -> possible variants
        "Hips": ["hip", "Hips", "pelvis", "Pelvis"],
        "Spine": ["abdomen", "Spine", "Spine1", "spine"],
        "Spine1": ["abdomen", "Spine1", "spine1"],
        "Spine2": ["chest", "Spine2", "Chest"],  # chest is the upper torso
        "Neck": ["neck", "Neck", "neck1"],
        "Head": ["head", "Head"],

        # Right arm
        "RightShoulder": ["rCollar", "RightShoulder", "rShoulder", "R_Shoulder"],
        "RightArm": ["rShldr", "RightArm", "rUpperArm", "R_UpperArm"],
        "RightForeArm": ["rForeArm", "RightForeArm", "rForearm", "R_Forearm"],
        "RightHand": ["rHand", "RightHand", "R_Hand"],

        # Left arm
        "LeftShoulder": ["lCollar", "LeftShoulder", "lShoulder", "L_Shoulder"],
        "LeftArm": ["lShldr", "LeftArm", "lUpperArm", "L_UpperArm"],
        "LeftForeArm": ["lForeArm", "LeftForeArm", "lForearm", "L_Forearm"],
        "LeftHand": ["lHand", "LeftHand", "L_Hand"],

        # Right leg
        "RightUpLeg": ["rThigh", "RightUpLeg", "rUpperLeg", "R_UpperLeg"],
        "RightLeg": ["rShin", "RightLeg", "rLowerLeg", "R_LowerLeg"],
        "RightFoot": ["rFoot", "RightFoot", "R_Foot"],
        "RightToeBase": ["rToe", "RightToeBase", "R_Toe"],

        # Left leg
        "LeftUpLeg": ["lThigh", "LeftUpLeg", "lUpperLeg", "L_UpperLeg"],
        "LeftLeg": ["lShin", "LeftLeg", "lLowerLeg", "L_LowerLeg"],
        "LeftFoot": ["lFoot", "LeftFoot", "L_Foot"],
        "LeftToeBase": ["lToe", "LeftToeBase", "L_Toe"],
    }

    result_mapping = {}
    for expected_name, possible_names in mappings.items():
        for poss_name in possible_names:
            if poss_name in bvh_joints:
                result_mapping[expected_name] = poss_name
                break

    return result_mapping


def load_bvh_with_mapping(bvh_file):
    """Load BVH file and remap joints to GMR expected format."""

    # Read BVH file
    anim = read_bvh(bvh_file)

    # Get joint names
    names = anim.bones

    print(f"Found {len(names)} joints in BVH file")
    print(f"Joint names: {names[:20]}...")  # Print first 20

    # Create mapping
    joint_mapping = create_joint_mapping(names)
    print(f"Created mapping for {len(joint_mapping)} joints")

    # Perform forward kinematics to get global positions and rotations
    global_data = utils.quat_fk(anim.quats, anim.pos, anim.parents)

    # Rotation transformation (from LAFAN1 loader)
    rotation_matrix = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    rotation_quat = R.from_matrix(rotation_matrix).as_quat(scalar_first=True)

    # Create remapped frames
    frames = []
    for frame_idx in range(anim.pos.shape[0]):
        frame_data = {}

        # Map each joint with proper global transformation
        for gmr_name, bvh_name in joint_mapping.items():
            if bvh_name in names:
                joint_idx = names.index(bvh_name)
                # Apply rotation transformation and convert cm to m
                orientation = utils.quat_mul(rotation_quat, global_data[0][frame_idx, joint_idx])
                position = global_data[1][frame_idx, joint_idx] @ rotation_matrix.T / 100.0
                frame_data[gmr_name] = (position, orientation)

        # Handle special cases for LAFAN1 format - create FootMod joints
        # These are required by GMR for proper foot placement
        if "LeftFoot" in frame_data:
            if "LeftToeBase" in frame_data:
                # Use combination if toe exists
                frame_data["LeftFootMod"] = (
                    frame_data["LeftFoot"][0],
                    frame_data["LeftToeBase"][1]
                )
            else:
                # Otherwise just use foot data
                frame_data["LeftFootMod"] = frame_data["LeftFoot"]

        if "RightFoot" in frame_data:
            if "RightToeBase" in frame_data:
                # Use combination if toe exists
                frame_data["RightFootMod"] = (
                    frame_data["RightFoot"][0],
                    frame_data["RightToeBase"][1]
                )
            else:
                # Otherwise just use foot data
                frame_data["RightFootMod"] = frame_data["RightFoot"]

        frames.append(frame_data)

    # Calculate human height from the last frame (similar to LAFAN1 loader)
    if frames:
        last_frame = frames[-1]
        head_height = last_frame.get("Head", (np.array([0,0,0]), None))[0][2]
        left_foot_height = last_frame.get("LeftFootMod", (np.array([0,0,0]), None))[0][2]
        right_foot_height = last_frame.get("RightFootMod", (np.array([0,0,0]), None))[0][2]
        height = head_height - min(left_foot_height, right_foot_height)

        # Use fixed height like LAFAN1 loader does
        height = 1.75  # meters
    else:
        height = 1.75

    print(f"Using human height: {height:.2f} m")
    print(f"Loaded {len(frames)} frames")

    return frames, height


def main():
    parser = argparse.ArgumentParser(description="Retarget BVH to G1 robot")
    parser.add_argument("--bvh_file", required=True, help="Path to BVH file")
    parser.add_argument("--robot", default="unitree_g1",
                       choices=["unitree_g1", "unitree_g1_with_hands"])
    parser.add_argument("--save_path", required=True, help="Output .pkl file")
    parser.add_argument("--video_path", help="Optional video output")
    parser.add_argument("--record_video", action="store_true")
    parser.add_argument("--rate_limit", action="store_true")
    parser.add_argument("--fps", type=int, default=60, help="Output FPS")

    args = parser.parse_args()

    # Create output directory
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    # Load and remap BVH
    print(f"Loading BVH file: {args.bvh_file}")
    frames, human_height = load_bvh_with_mapping(args.bvh_file)

    # Initialize retargeter
    print(f"Initializing GMR retargeter for {args.robot}")
    retargeter = GMR(
        src_human="bvh",
        tgt_robot=args.robot,
        actual_human_height=human_height,
    )

    # Initialize viewer
    viewer = RobotMotionViewer(
        robot_type=args.robot,
        motion_fps=args.fps,
        transparent_robot=0,
        record_video=args.record_video,
        video_path=args.video_path if args.video_path else "output.mp4",
    )

    # Retarget all frames
    print("Retargeting motion...")
    qpos_list = []

    for i, frame_data in enumerate(tqdm(frames, desc="Processing")):
        # Retarget frame
        qpos = retargeter.retarget(frame_data)
        qpos_list.append(qpos)

        # Visualize
        viewer.step(
            root_pos=qpos[:3],
            root_rot=qpos[3:7],
            dof_pos=qpos[7:],
            human_motion_data=retargeter.scaled_human_data,
            rate_limit=args.rate_limit,
        )

    # Save output
    print(f"Saving to {args.save_path}")
    root_pos = np.array([qpos[:3] for qpos in qpos_list])
    root_rot = np.array([qpos[3:7][[1,2,3,0]] for qpos in qpos_list])  # wxyz -> xyzw
    dof_pos = np.array([qpos[7:] for qpos in qpos_list])

    motion_data = {
        "fps": args.fps,
        "root_pos": root_pos,
        "root_rot": root_rot,
        "dof_pos": dof_pos,
        "local_body_pos": None,
        "link_body_list": None,
    }

    with open(args.save_path, "wb") as f:
        pickle.dump(motion_data, f)

    print(f"✓ Saved {len(qpos_list)} frames to {args.save_path}")

    viewer.close()


if __name__ == "__main__":
    main()
