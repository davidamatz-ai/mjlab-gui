#!/usr/bin/env python3
"""
Convert GMR retargeted pickle file to CSV format for mjlab GUI.

The CSV format matches LAFAN1 retargeted dataset:
- Columns: root_pos (3), root_rot (4 as xyzw quaternion), dof_pos (29 for G1)
- No header row
- One line per frame
"""

import pickle
import numpy as np
import argparse
import os


def pkl_to_csv(pkl_path, csv_path):
    """Convert GMR pickle file to CSV format."""

    # Load pickle file
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    print(f"Loaded pickle file: {pkl_path}")
    print(f"Keys: {data.keys()}")

    # Extract data
    root_pos = data['root_pos']  # Shape: (num_frames, 3)
    root_rot = data['root_rot']  # Shape: (num_frames, 4) - already in xyzw format from GMR
    dof_pos = data['dof_pos']    # Shape: (num_frames, num_dofs)

    num_frames = root_pos.shape[0]
    num_dofs = dof_pos.shape[1]

    print(f"Frames: {num_frames}")
    print(f"DOFs: {num_dofs}")
    print(f"Root pos shape: {root_pos.shape}")
    print(f"Root rot shape: {root_rot.shape}")
    print(f"DOF pos shape: {dof_pos.shape}")

    # Combine all data: root_pos (3) + root_rot (4) + dof_pos (29) = 36 columns
    csv_data = np.concatenate([root_pos, root_rot, dof_pos], axis=1)

    print(f"CSV data shape: {csv_data.shape}")

    # Save to CSV (no header)
    np.savetxt(csv_path, csv_data, delimiter=',', fmt='%.6f')

    print(f"✓ Saved CSV to: {csv_path}")
    print(f"  Frames: {num_frames}")
    print(f"  Columns: {csv_data.shape[1]}")


def main():
    parser = argparse.ArgumentParser(description='Convert GMR pickle to CSV')
    parser.add_argument('--pkl', required=True, help='Input pickle file')
    parser.add_argument('--csv', required=True, help='Output CSV file')

    args = parser.parse_args()

    # Create output directory if needed
    os.makedirs(os.path.dirname(args.csv) if os.path.dirname(args.csv) else '.', exist_ok=True)

    pkl_to_csv(args.pkl, args.csv)


if __name__ == "__main__":
    main()
