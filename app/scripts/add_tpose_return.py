#!/usr/bin/env python3
"""
Add T-Pose Return to Motion CSV

Appends the initial T-pose to the end of a motion CSV file
so the motion smoothly returns to the starting position.
"""

import numpy as np
from pathlib import Path
import argparse


def add_tpose_return(csv_file: str, num_transition_frames: int = 30):
    """
    Add T-pose return to end of motion CSV.
    
    Args:
        csv_file: Path to input CSV file
        num_transition_frames: Number of frames to interpolate back to T-pose
    """
    print(f"Processing {csv_file}...")
    
    # Read the CSV file
    data = np.loadtxt(csv_file, delimiter=',')
    total_frames = len(data)
    print(f"Original frames: {total_frames}")
    
    # Extract the T-pose (first frame)
    tpose = data[0]
    
    # Get the last frame of the motion
    last_frame = data[-1]
    
    # Create smooth transition from last frame back to T-pose
    transition_frames = []
    for i in range(1, num_transition_frames + 1):
        alpha = i / num_transition_frames  # Interpolation factor (0 to 1)
        interpolated_frame = (1 - alpha) * last_frame + alpha * tpose
        transition_frames.append(interpolated_frame)
    
    # Combine original data with transition frames
    new_data = np.vstack([data, np.array(transition_frames)])
    
    # Save back to the same file
    np.savetxt(csv_file, new_data, delimiter=',', fmt='%.6f')
    
    print(f"✓ Added {num_transition_frames} transition frames")
    print(f"New total frames: {len(new_data)}")
    print(f"File updated: {csv_file}")


def main():
    parser = argparse.ArgumentParser(description='Add T-pose return to motion CSV')
    parser.add_argument('--input', type=str, required=True,
                       help='Input CSV file')
    parser.add_argument('--transition_frames', type=int, default=30,
                       help='Number of frames to interpolate back to T-pose')
    
    args = parser.parse_args()
    
    add_tpose_return(args.input, args.transition_frames)


if __name__ == "__main__":
    main()

