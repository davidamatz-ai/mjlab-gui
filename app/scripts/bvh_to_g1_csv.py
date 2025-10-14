#!/usr/bin/env python3
"""Convert macarena BVH to G1 robot CSV format."""

import numpy as np
import re
from pathlib import Path
from scipy.spatial.transform import Rotation
from datetime import datetime

def parse_bvh_motion(bvh_file):
    """Parse BVH file and extract motion data."""
    with open(bvh_file, 'r') as f:
        lines = f.readlines()

    # Find MOTION section
    motion_start = None
    for i, line in enumerate(lines):
        if line.strip() == "MOTION":
            motion_start = i
            break

    if motion_start is None:
        raise ValueError("No MOTION section found in BVH")

    # Parse header
    frames_line = lines[motion_start + 1].strip()
    frame_time_line = lines[motion_start + 2].strip()

    num_frames = int(re.search(r'Frames:\s+(\d+)', frames_line).group(1))
    frame_time = float(re.search(r'Frame Time:\s+([\d.]+)', frame_time_line).group(1))
    fps = 1.0 / frame_time

    print(f"BVH Info: {num_frames} frames @ {fps:.1f} FPS")

    # Parse motion data
    motion_data = []
    for i in range(motion_start + 3, motion_start + 3 + num_frames):
        if i < len(lines):
            values = [float(x) for x in lines[i].strip().split()]
            motion_data.append(values)

    return np.array(motion_data), fps

def map_bvh_to_g1(bvh_data):
    """
    Map BVH motion data to G1 robot CSV format.

    BVH has full skeleton with rotations in degrees (XYZ Euler).
    G1 CSV format: [x, y, z, qx, qy, qz, qw, joint1, ..., joint29]

    This is a simplified mapping that extracts key motions.
    """
    num_frames = len(bvh_data)
    g1_data = np.zeros((num_frames, 36))

    for frame_idx, frame in enumerate(bvh_data):
        # Base position (from root Hip position, scaled for G1 height)
        # BVH columns 0-2 are Hips Xposition, Yposition, Zposition
        # Scale from BVH units (~13 units) to G1 height (~0.77m)
        scale_factor = 0.77 / 13.0

        g1_data[frame_idx, 0] = frame[0] * scale_factor  # x
        g1_data[frame_idx, 1] = frame[2] * scale_factor  # z (BVH Z is forward)
        g1_data[frame_idx, 2] = frame[1] * scale_factor + 0.77  # y (height)

        # Base orientation (from root Hip rotation)
        # BVH columns 3-5 are Hips Xrotation, Yrotation, Zrotation (degrees, XYZ order)
        hip_rot_deg = frame[3:6]
        hip_rot_rad = np.deg2rad(hip_rot_deg)

        # Convert XYZ Euler to quaternion
        r = Rotation.from_euler('xyz', hip_rot_rad, degrees=False)
        quat = r.as_quat()  # Returns [x, y, z, w]

        g1_data[frame_idx, 3] = quat[0]  # qx
        g1_data[frame_idx, 4] = quat[1]  # qy
        g1_data[frame_idx, 5] = quat[2]  # qz
        g1_data[frame_idx, 6] = quat[3]  # qw

        # Joint angles - simplified mapping
        # For macarena dance, key movements are in:
        # - Spine rotations
        # - Shoulder/arm movements
        # - Hip/leg movements

        # This is a rough approximation - proper IK would be needed for accurate retargeting
        # For now, we'll extract key rotations and scale them down

        # Spine joints (simplified)
        if len(frame) > 9:  # Spine rotation
            spine_rot = np.deg2rad(frame[9:12])
            g1_data[frame_idx, 7] = spine_rot[0] * 0.3  # Left hip yaw
            g1_data[frame_idx, 8] = spine_rot[1] * 0.2  # Left hip roll
            g1_data[frame_idx, 9] = spine_rot[2] * 0.2  # Left hip pitch

        # Arms - extract shoulder and elbow rotations
        # Left arm starts around index 40-50 in BVH
        if len(frame) > 50:
            # Left shoulder (approximate from LeftArm rotation)
            left_arm_rot = np.deg2rad(frame[44:47])
            g1_data[frame_idx, 19] = left_arm_rot[0] * 0.5  # Left shoulder pitch
            g1_data[frame_idx, 20] = left_arm_rot[1] * 0.5  # Left shoulder roll
            g1_data[frame_idx, 21] = left_arm_rot[2] * 0.5  # Left shoulder yaw

            # Left elbow (approximate from LeftForeArm rotation)
            if len(frame) > 56:
                left_forearm_rot = np.deg2rad(frame[50:53])
                g1_data[frame_idx, 22] = left_forearm_rot[0] * 0.6  # Left elbow pitch

        # Right arm (mirror the pattern, different index in BVH)
        # Right arm data is further in the BVH channel list
        if len(frame) > 200:
            # Rough approximation for right arm
            g1_data[frame_idx, 26] = -g1_data[frame_idx, 19]  # Mirror left
            g1_data[frame_idx, 27] = -g1_data[frame_idx, 20]
            g1_data[frame_idx, 28] = -g1_data[frame_idx, 21]
            g1_data[frame_idx, 29] = -g1_data[frame_idx, 22]

        # Legs - keep mostly straight for standing dance
        # Small hip and knee bends
        g1_data[frame_idx, 10] = -0.1  # Left knee (slight bend)
        g1_data[frame_idx, 17] = -0.1  # Right knee

    return g1_data

def main():
    bvh_file = Path("app/datasets/segmented_motions/macarena.bvh")

    if not bvh_file.exists():
        print(f"❌ BVH file not found: {bvh_file}")
        return

    print(f"📂 Reading BVH: {bvh_file}")
    bvh_data, fps = parse_bvh_motion(bvh_file)

    print(f"🔄 Converting to G1 format...")
    g1_data = map_bvh_to_g1(bvh_data)

    # Save to CSV
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = Path("app/datasets/segmented_motions") / f"macarena_g1_{timestamp}.csv"

    np.savetxt(output_file, g1_data, delimiter=',', fmt='%.6f')

    print(f"✅ Generated macarena motion CSV!")
    print(f"   File: {output_file}")
    print(f"   Frames: {len(g1_data)}")
    print(f"   Duration: {len(g1_data)/fps:.2f}s @ {fps:.1f} FPS")
    print(f"   Format: 36 columns (x,y,z, qx,qy,qz,qw, 29 joints)")
    print(f"\n💡 Note: This is a simplified conversion.")
    print(f"   For accurate retargeting, use GMR toolkit with proper IK.")
    print(f"   This version approximates key dance movements.")

if __name__ == "__main__":
    main()
