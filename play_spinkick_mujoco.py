#!/usr/bin/env python3
"""
Simple MuJoCo playback for spinkick motion
"""
import mujoco
import mujoco.viewer
import pandas as pd
import numpy as np

# Paths (relative to script location)
from pathlib import Path
SCRIPT_DIR = Path(__file__).parent
CSV_PATH = SCRIPT_DIR / "app/datasets/segmented_motions/spinkick_safe_motion.csv"
MODEL_PATH = SCRIPT_DIR / "external/RoboJuDo/assets/robots/g1/g1_29dof_rev_1_0.xml"

print("=" * 80)
print("🤖 Spinkick MuJoCo Playback")
print("=" * 80)

# Load motion data
print(f"\nLoading motion: {CSV_PATH}")
motion_df = pd.read_csv(CSV_PATH)
print(f"  Frames: {len(motion_df)}")

# Get joint names (all columns except 'frame')
joint_columns = [col for col in motion_df.columns if col != 'frame']
print(f"  Joints: {len(joint_columns)}")

# Load MuJoCo model
print(f"\nLoading MuJoCo model: {MODEL_PATH}")
model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

# Reset to initial state
mujoco.mj_resetData(model, data)

# Motion playback state
frame_idx = 0
frame_counter = 0
playback_speed = 1  # frames per physics step

print(f"\n🎬 Starting playback...")
print(f"   Controls:")
print(f"     - Space: Pause/Resume")
print(f"     - R: Reset")
print(f"     - ESC: Exit")
print("=" * 80)

def controller(model, data):
    global frame_idx, frame_counter

    # Update frame based on playback speed
    frame_counter += playback_speed
    if frame_counter >= 1:
        frame_idx = (frame_idx + 1) % len(motion_df)
        frame_counter = 0

    # Get joint positions for current frame
    motion_frame = motion_df.iloc[frame_idx]

    # Set joint positions (skip root, start from joint 0)
    for i, joint_name in enumerate(joint_columns):
        data.qpos[7 + i] = motion_frame[joint_name]

# Launch viewer
with mujoco.viewer.launch_passive(model, data) as viewer:
    # Set camera
    viewer.cam.distance = 3.0
    viewer.cam.elevation = -20
    viewer.cam.azimuth = 90

    # Run simulation
    while viewer.is_running():
        # Apply motion
        controller(model, data)

        # Step simulation
        mujoco.mj_step(model, data)

        # Sync viewer
        viewer.sync()

print("\n✅ Playback ended")
