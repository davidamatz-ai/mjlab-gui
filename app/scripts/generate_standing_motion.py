#!/usr/bin/env python3
"""Generate a standing still motion CSV for Unitree G1."""

import numpy as np
import sys
from pathlib import Path

def generate_standing_motion(num_frames=72, output_path=None):
    """
    Generate a standing still motion CSV.

    Args:
        num_frames: Number of frames to generate
        output_path: Path to save CSV file
    """

    # Define standing pose
    # Format: x, y, z, qx, qy, qz, qw, joint1, joint2, ..., joint29
    standing_pose = np.zeros(36)

    # Base position (standing height for G1)
    standing_pose[0] = 0.0      # x
    standing_pose[1] = 0.0      # y
    standing_pose[2] = 0.77     # z (standing height)

    # Base orientation (upright, identity quaternion)
    standing_pose[3] = 0.0      # qx
    standing_pose[4] = 0.0      # qy
    standing_pose[5] = 0.0      # qz
    standing_pose[6] = 1.0      # qw

    # Joints 7-35 (29 joints total)
    # Most joints at 0 for neutral standing
    standing_pose[7:36] = 0.0

    # Optional: Slight adjustments for natural standing
    # Shoulders (arms down naturally)
    # standing_pose[23] = 0.2   # Left shoulder roll (optional)
    # standing_pose[30] = -0.2  # Right shoulder roll (optional)

    # Create motion data: repeat standing pose for all frames
    motion_data = np.tile(standing_pose, (num_frames, 1))

    # Save to CSV
    if output_path:
        np.savetxt(output_path, motion_data, delimiter=',', fmt='%.6f')
        print(f"✅ Generated {num_frames}-frame standing motion: {output_path}")
        print(f"   Format: 36 columns (x,y,z, qx,qy,qz,qw, 29 joints)")
        print(f"   All joints at neutral (0.0) for standing still")
        return output_path

    return motion_data

if __name__ == "__main__":
    from datetime import datetime

    # Default: match latest crop CSV frame count
    num_frames = 72

    # Create output path
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("app/datasets/segmented_motions")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"standing_still_{num_frames}frames_{timestamp}.csv"

    # Allow custom frame count from command line
    if len(sys.argv) > 1:
        num_frames = int(sys.argv[1])
        output_path = output_dir / f"standing_still_{num_frames}frames_{timestamp}.csv"

    generate_standing_motion(num_frames, output_path)

    print(f"\n📊 Motion Details:")
    print(f"   Frames: {num_frames}")
    print(f"   Duration: {num_frames/30:.2f}s @ 30 FPS")
    print(f"   Robot: Unitree G1")
    print(f"   Pose: Neutral standing (all joints at 0)")
