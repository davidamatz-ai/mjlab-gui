#!/usr/bin/env python3
"""
Retarget Mixamo-format BVH (from Blender) to G1 robot.

Mixamo skeleton uses names like: mixamorig:Hips, mixamorig:Spine, mixamorig:LeftArm, etc.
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


def load_mixamo_bvh(bvh_file):
    """Load Mixamo BVH using GMR's FBX loader (which supports Mixamo naming)."""

    print(f"Loading Mixamo BVH: {bvh_file}")

    # Use GMR's existing FBX/Mixamo loading code
    from general_motion_retargeting.utils.fbx_loader import load_fbx_as_motion_data

    # The FBX loader can handle BVH with Mixamo naming too
    try:
        frames, human_height = load_fbx_as_motion_data(bvh_file)
        print(f"✓ Loaded {len(frames)} frames, height: {human_height:.3f}m")
        return frames, human_height
    except Exception as e:
        print(f"✗ Error loading with FBX loader: {e}")

        # Fallback: manual loading
        print("Trying manual Mixamo BVH parsing...")
        return load_mixamo_bvh_manual(bvh_file)


def load_mixamo_bvh_manual(bvh_file):
    """Manual Mixamo BVH loading (fallback)."""

    # Read BVH and map Mixamo joint names to LAFAN1/GMR format
    from general_motion_retargeting.utils.lafan_vendor.extract import read_bvh
    import general_motion_retargeting.utils.lafan_vendor.utils as utils
    from scipy.spatial.transform import Rotation as R

    anim = read_bvh(bvh_file)
    names = anim.bones

    print(f"Found {len(names)} joints in BVH")

    # Mixamo -> LAFAN1 mapping
    joint_mapping = {
        "Hips": ["mixamorig:Hips", "Hips"],
        "Spine": ["mixamorig:Spine", "Spine"],
        "Spine1": ["mixamorig:Spine1", "Spine1"],
        "Spine2": ["mixamorig:Spine2", "Spine2"],
        "Neck": ["mixamorig:Neck", "Neck"],
        "Head": ["mixamorig:Head", "Head"],

        "RightShoulder": ["mixamorig:RightShoulder", "RightShoulder"],
        "RightArm": ["mixamorig:RightArm", "RightArm"],
        "RightForeArm": ["mixamorig:RightForeArm", "RightForeArm"],
        "RightHand": ["mixamorig:RightHand", "RightHand"],

        "LeftShoulder": ["mixamorig:LeftShoulder", "LeftShoulder"],
        "LeftArm": ["mixamorig:LeftArm", "LeftArm"],
        "LeftForeArm": ["mixamorig:LeftForeArm", "LeftForeArm"],
        "LeftHand": ["mixamorig:LeftHand", "LeftHand"],

        "RightUpLeg": ["mixamorig:RightUpLeg", "RightUpLeg"],
        "RightLeg": ["mixamorig:RightLeg", "RightLeg"],
        "RightFoot": ["mixamorig:RightFoot", "RightFoot"],
        "RightToeBase": ["mixamorig:RightToeBase", "RightToe"],

        "LeftUpLeg": ["mixamorig:LeftUpLeg", "LeftUpLeg"],
        "LeftLeg": ["mixamorig:LeftLeg", "LeftLeg"],
        "LeftFoot": ["mixamorig:LeftFoot", "LeftFoot"],
        "LeftToeBase": ["mixamorig:LeftToeBase", "LeftToe"],
    }

    # Create reverse mapping
    result_mapping = {}
    for gmr_name, possible_names in joint_mapping.items():
        for poss_name in possible_names:
            if poss_name in names:
                result_mapping[gmr_name] = poss_name
                break

    print(f"Mapped {len(result_mapping)} joints")

    # Forward kinematics
    global_data = utils.quat_fk(anim.quats, anim.pos, anim.parents)

    # Mixamo BVH from Blender is already in correct coordinate system
    # Just need to apply proper scaling
    rotation_matrix = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    rotation_quat = R.from_matrix(rotation_matrix).as_quat(scalar_first=True)

    frames = []
    for frame_idx in tqdm(range(anim.pos.shape[0]), desc="Loading BVH"):
        frame_data = {}

        for gmr_name, bvh_name in result_mapping.items():
            if bvh_name in names:
                joint_idx = names.index(bvh_name)
                orientation = utils.quat_mul(rotation_quat, global_data[0][frame_idx, joint_idx])
                position = global_data[1][frame_idx, joint_idx] @ rotation_matrix.T / 100.0
                frame_data[gmr_name] = (position, orientation)

        # FootMod joints
        if "LeftFoot" in frame_data:
            if "LeftToeBase" in frame_data:
                frame_data["LeftFootMod"] = (frame_data["LeftFoot"][0], frame_data["LeftToeBase"][1])
            else:
                frame_data["LeftFootMod"] = frame_data["LeftFoot"]

        if "RightFoot" in frame_data:
            if "RightToeBase" in frame_data:
                frame_data["RightFootMod"] = (frame_data["RightFoot"][0], frame_data["RightToeBase"][1])
            else:
                frame_data["RightFootMod"] = frame_data["RightFoot"]

        frames.append(frame_data)

    # Calculate height
    if frames:
        last_frame = frames[-1]
        head_z = last_frame.get("Head", (np.array([0,0,0]), None))[0][2]
        lfoot_z = last_frame.get("LeftFootMod", (np.array([0,0,0]), None))[0][2]
        rfoot_z = last_frame.get("RightFootMod", (np.array([0,0,0]), None))[0][2]
        height = head_z - min(lfoot_z, rfoot_z)
    else:
        height = 1.75

    print(f"✓ Loaded {len(frames)} frames, estimated height: {height:.3f}m")

    return frames, height


def main():
    parser = argparse.ArgumentParser(description="Retarget Mixamo BVH to G1")
    parser.add_argument("--bvh_file", required=True, help="Mixamo BVH file")
    parser.add_argument("--robot", default="unitree_g1")
    parser.add_argument("--save_path", required=True, help="Output .pkl file")
    parser.add_argument("--csv_path", help="Optional CSV output")
    parser.add_argument("--video_path", help="Video output path")
    parser.add_argument("--record_video", action="store_true")
    parser.add_argument("--fps", type=int, default=30)

    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    # Load BVH
    frames, human_height = load_mixamo_bvh_manual(args.bvh_file)

    # Initialize GMR
    print(f"\nInitializing GMR...")
    retargeter = GMR(
        src_human="bvh",
        tgt_robot=args.robot,
        actual_human_height=human_height,
        solver="daqp",
        damping=1e-1,
        verbose=False,
    )

    # Viewer
    viewer = RobotMotionViewer(
        robot_type=args.robot,
        motion_fps=args.fps,
        transparent_robot=0,
        record_video=args.record_video,
        video_path=args.video_path if args.video_path else "output.mp4",
    )

    # Retarget
    print(f"Retargeting {len(frames)} frames...")
    qpos_list = []

    for frame_data in tqdm(frames, desc="Retargeting"):
        qpos = retargeter.retarget(frame_data)
        qpos_list.append(qpos)

        viewer.step(
            root_pos=qpos[:3],
            root_rot=qpos[3:7],
            dof_pos=qpos[7:],
            human_motion_data=retargeter.scaled_human_data,
            rate_limit=False,
        )

    # Save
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

    print(f"✓ Saved: {args.save_path}")

    if args.csv_path:
        os.makedirs(os.path.dirname(args.csv_path), exist_ok=True)
        csv_data = np.concatenate([root_pos, root_rot, dof_pos], axis=1)
        np.savetxt(args.csv_path, csv_data, delimiter=',', fmt='%.6f')
        print(f"✓ Saved CSV: {args.csv_path}")

    viewer.close()


if __name__ == "__main__":
    main()
