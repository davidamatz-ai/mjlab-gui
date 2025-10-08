#!/usr/bin/env python3
"""
Improved BVH to G1 retargeting with better skeleton handling.

This version:
1. Analyzes the BVH skeleton to calculate actual human height
2. Creates proper joint mappings dynamically
3. Uses improved IK weights for better retargeting quality
"""

import sys
import argparse
import pathlib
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


def analyze_bvh_skeleton(bvh_file):
    """Analyze BVH skeleton and calculate actual human height."""

    try:
        anim = read_bvh(bvh_file)
        names = anim.bones
    except Exception as e:
        print(f"⚠️  Could not parse BVH with LAFAN1 reader: {e}")
        print(f"Using default height 1.75m")
        return 1.75, []

    print(f"\n[Skeleton Analysis]")
    print(f"Total joints: {len(names)}")
    print(f"Total frames: {anim.pos.shape[0]}")
    print(f"First 10 joint names: {names[:10]}")

    # Perform forward kinematics on a T-pose frame (usually first or last frame)
    # Try last frame which is often a T-pose
    frame_idx = -1
    global_data = utils.quat_fk(anim.quats, anim.pos, anim.parents)

    # Rotation transformation (from LAFAN1 loader)
    rotation_matrix = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])

    # Find key joints and calculate height
    hip_pos = None
    head_pos = None
    foot_pos = None

    for i, name in enumerate(names):
        global_pos = global_data[1][frame_idx, i] @ rotation_matrix.T / 100.0  # cm to m

        if name.lower() in ['hip', 'hips', 'pelvis']:
            hip_pos = global_pos
            print(f"Hip position ({name}): {hip_pos}")
        elif name.lower() in ['head']:
            head_pos = global_pos
            print(f"Head position ({name}): {head_pos}")
        elif name.lower() in ['lfoot', 'leftfoot', 'l_foot']:
            foot_pos = global_pos
            print(f"Foot position ({name}): {foot_pos}")

    # Calculate height
    if head_pos is not None and foot_pos is not None:
        height = head_pos[2] - foot_pos[2]
    elif head_pos is not None and hip_pos is not None:
        # Estimate: head to hip is roughly 55% of total height
        height = (head_pos[2] - hip_pos[2]) / 0.55
    else:
        print("⚠️  Could not calculate height from skeleton, using default 1.75m")
        height = 1.75

    print(f"Estimated human height: {height:.3f} m")

    return height, names


def create_joint_mapping(bvh_joints):
    """
    Create a mapping from custom BVH joint names to GMR expected names.
    Returns dict mapping GMR names -> BVH names
    """
    mappings = {
        # Standard LAFAN1 names -> possible variants (including Mixamo naming)
        "Hips": ["hip", "Hips", "pelvis", "Pelvis", "mixamorig:Hips"],
        "Spine": ["abdomen", "Spine", "Spine1", "spine", "mixamorig:Spine"],
        "Spine1": ["abdomen", "Spine1", "spine1", "mixamorig:Spine1"],
        "Spine2": ["chest", "Spine2", "Chest", "mixamorig:Spine2"],
        "Neck": ["neck", "Neck", "neck1", "mixamorig:Neck"],
        "Head": ["head", "Head", "mixamorig:Head"],

        # Right arm
        "RightShoulder": ["rCollar", "RightShoulder", "rShoulder", "R_Shoulder", "mixamorig:RightShoulder"],
        "RightArm": ["rShldr", "RightArm", "rUpperArm", "R_UpperArm", "mixamorig:RightArm"],
        "RightForeArm": ["rForeArm", "RightForeArm", "rForearm", "R_Forearm", "mixamorig:RightForeArm"],
        "RightHand": ["rHand", "RightHand", "R_Hand", "mixamorig:RightHand"],

        # Left arm
        "LeftShoulder": ["lCollar", "LeftShoulder", "lShoulder", "L_Shoulder", "mixamorig:LeftShoulder"],
        "LeftArm": ["lShldr", "LeftArm", "lUpperArm", "L_UpperArm", "mixamorig:LeftArm"],
        "LeftForeArm": ["lForeArm", "LeftForeArm", "lForearm", "L_Forearm", "mixamorig:LeftForeArm"],
        "LeftHand": ["lHand", "LeftHand", "L_Hand", "mixamorig:LeftHand"],

        # Right leg
        "RightUpLeg": ["rThigh", "RightUpLeg", "rUpperLeg", "R_UpperLeg", "mixamorig:RightUpLeg"],
        "RightLeg": ["rShin", "RightLeg", "rLowerLeg", "R_LowerLeg", "mixamorig:RightLeg"],
        "RightFoot": ["rFoot", "RightFoot", "R_Foot", "mixamorig:RightFoot"],
        "RightToeBase": ["rToe", "RightToeBase", "R_Toe", "RightToe", "mixamorig:RightToeBase"],

        # Left leg
        "LeftUpLeg": ["lThigh", "LeftUpLeg", "lUpperLeg", "L_UpperLeg", "mixamorig:LeftUpLeg"],
        "LeftLeg": ["lShin", "LeftLeg", "lLowerLeg", "L_LowerLeg", "mixamorig:LeftLeg"],
        "LeftFoot": ["lFoot", "LeftFoot", "L_Foot", "mixamorig:LeftFoot"],
        "LeftToeBase": ["lToe", "LeftToeBase", "L_Toe", "LeftToe", "mixamorig:LeftToeBase"],
    }

    result_mapping = {}
    for expected_name, possible_names in mappings.items():
        for poss_name in possible_names:
            if poss_name in bvh_joints:
                result_mapping[expected_name] = poss_name
                break

    print(f"\n[Joint Mapping]")
    print(f"Mapped {len(result_mapping)} joints:")
    for gmr_name, bvh_name in sorted(result_mapping.items()):
        print(f"  {gmr_name:20s} <- {bvh_name}")

    return result_mapping


def load_bvh_with_mapping(bvh_file):
    """Load BVH file and remap joints to GMR expected format."""

    # Analyze skeleton first
    human_height, names = analyze_bvh_skeleton(bvh_file)

    # Read BVH file
    anim = read_bvh(bvh_file)

    # Create mapping
    joint_mapping = create_joint_mapping(names)

    # Perform forward kinematics to get global positions and rotations
    global_data = utils.quat_fk(anim.quats, anim.pos, anim.parents)

    # Rotation transformation (from LAFAN1 loader)
    rotation_matrix = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    rotation_quat = R.from_matrix(rotation_matrix).as_quat(scalar_first=True)

    # Create remapped frames
    print(f"\n[Processing Frames]")
    frames = []
    for frame_idx in tqdm(range(anim.pos.shape[0]), desc="Loading BVH"):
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
        if "LeftFoot" in frame_data:
            if "LeftToeBase" in frame_data:
                # Use toe orientation with foot position for better foot placement
                frame_data["LeftFootMod"] = (
                    frame_data["LeftFoot"][0],
                    frame_data["LeftToeBase"][1]
                )
            else:
                frame_data["LeftFootMod"] = frame_data["LeftFoot"]

        if "RightFoot" in frame_data:
            if "RightToeBase" in frame_data:
                frame_data["RightFootMod"] = (
                    frame_data["RightFoot"][0],
                    frame_data["RightToeBase"][1]
                )
            else:
                frame_data["RightFootMod"] = frame_data["RightFoot"]

        frames.append(frame_data)

    print(f"✓ Loaded {len(frames)} frames")
    print(f"✓ Using human height: {human_height:.3f} m")

    return frames, human_height


def main():
    parser = argparse.ArgumentParser(description="Improved BVH to G1 retargeting")
    parser.add_argument("--bvh_file", required=True, help="Path to BVH file")
    parser.add_argument("--robot", default="unitree_g1",
                       choices=["unitree_g1", "unitree_g1_with_hands"])
    parser.add_argument("--save_path", required=True, help="Output .pkl file")
    parser.add_argument("--csv_path", help="Optional CSV output")
    parser.add_argument("--video_path", help="Optional video output")
    parser.add_argument("--record_video", action="store_true")
    parser.add_argument("--fps", type=int, default=30, help="Output FPS")
    parser.add_argument("--no_visualization", action="store_true", help="Skip visualization")

    args = parser.parse_args()

    # Create output directory
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    # Load and remap BVH
    print(f"\n{'='*60}")
    print(f"BVH to G1 Retargeting")
    print(f"{'='*60}")
    print(f"Input: {args.bvh_file}")
    print(f"Output: {args.save_path}")

    frames, human_height = load_bvh_with_mapping(args.bvh_file)

    # Initialize retargeter with calculated human height
    print(f"\n[GMR Initialization]")
    retargeter = GMR(
        src_human="bvh",
        tgt_robot=args.robot,
        actual_human_height=human_height,  # Use calculated height
        solver="daqp",
        damping=1e-1,  # Slightly lower damping for smoother motion
        verbose=True,
    )

    # Initialize viewer
    viewer = None
    if not args.no_visualization:
        viewer = RobotMotionViewer(
            robot_type=args.robot,
            motion_fps=args.fps,
            transparent_robot=0,
            record_video=args.record_video,
            video_path=args.video_path if args.video_path else "output.mp4",
        )

    # Retarget all frames
    print(f"\n[Retargeting Motion]")
    qpos_list = []

    for i, frame_data in enumerate(tqdm(frames, desc="Retargeting")):
        # Retarget frame
        qpos = retargeter.retarget(frame_data)
        qpos_list.append(qpos)

        # Visualize
        if viewer is not None:
            viewer.step(
                root_pos=qpos[:3],
                root_rot=qpos[3:7],
                dof_pos=qpos[7:],
                human_motion_data=retargeter.scaled_human_data,
                rate_limit=False,  # Don't rate limit for faster processing
            )

    # Save pickle output
    print(f"\n[Saving Output]")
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

    print(f"✓ Saved pickle: {args.save_path} ({len(qpos_list)} frames)")

    # Save CSV if requested
    if args.csv_path:
        os.makedirs(os.path.dirname(args.csv_path), exist_ok=True)
        csv_data = np.concatenate([root_pos, root_rot, dof_pos], axis=1)
        np.savetxt(args.csv_path, csv_data, delimiter=',', fmt='%.6f')
        print(f"✓ Saved CSV: {args.csv_path} ({csv_data.shape[0]} rows × {csv_data.shape[1]} cols)")

    if viewer is not None:
        viewer.close()

    print(f"\n{'='*60}")
    print(f"Retargeting Complete!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
