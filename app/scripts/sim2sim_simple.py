#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simple Sim2Sim implementation using mjlab simulation.
This provides sim2sim functionality without requiring the complex ROS 2 setup.
"""

import argparse
import sys
import subprocess
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Sim2Sim testing using mjlab simulation")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint file")
    parser.add_argument("--task", required=True, help="Task type (e.g., Tracking)")
    parser.add_argument("--robot_type", default="g1", help="Robot type (default: g1)")
    parser.add_argument("--start_step", type=int, default=0, help="Start step (default: 0)")
    parser.add_argument("--ext_pos_corr", action="store_true", help="Enable external position correction")
    
    args = parser.parse_args()
    
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"ERROR: Checkpoint not found: {checkpoint_path}")
        sys.exit(1)
    
    print(f"Starting Sim2Sim testing with mjlab simulation")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Task: {args.task}")
    print(f"Robot: {args.robot_type.upper()}")
    print(f"Start Step: {args.start_step}")
    print(f"Ext Pos Corr: {args.ext_pos_corr}")
    
    # Find the corresponding motion file
    motion_file = None
    if "dance2_subject5_2025-10-04_04-07-14" in str(checkpoint_path):
        motion_file = "app/datasets/processed/dance2_subject5_2025-10-04_04-07-14/motion.npz"
    elif "dance2_subject1" in str(checkpoint_path):
        motion_file = "app/datasets/processed/dance2_subject1.npz"
    elif "run1_subject2" in str(checkpoint_path):
        motion_file = "app/datasets/processed/run1_subject2.npz"
    else:
        print("ERROR: Could not find corresponding motion file for checkpoint")
        sys.exit(1)
    
    if not Path(motion_file).exists():
        print(f"ERROR: Motion file not found: {motion_file}")
        sys.exit(1)
    
    # Determine the correct task name
    task_name = "Mjlab-Tracking-Flat-Unitree-G1-Play"
    
    # Run the mjlab play script
    cmd = [
        "uv", "run", "python", "-m", "mjlab.scripts.play",
        "--task", task_name,
        "--checkpoint_file", str(checkpoint_path),
        "--motion_file", motion_file
    ]
    
    print(f"Running command: {' '.join(cmd)}")
    
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"ERROR: Command failed with exit code {e.returncode}")
        sys.exit(1)
    except Exception as e:
        print(f"ERROR: Error running simulation: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
