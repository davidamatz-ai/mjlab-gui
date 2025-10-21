#!/usr/bin/env python3
"""
Extract motion data from spinkick ONNX model and save as CSV for mjlab playback
"""
import numpy as np
import onnxruntime as ort
import pandas as pd
from pathlib import Path

# Paths
ONNX_PATH = "external/RoboJuDo/assets/models/g1/beyondmimic/spinkick_safe.onnx"
OUTPUT_CSV = "app/datasets/segmented_motions/spinkick_safe_motion.csv"

print("=" * 80)
print("🤖 Spinkick Motion Extractor")
print("=" * 80)

# Load ONNX model
print(f"\nLoading ONNX: {ONNX_PATH}")
session = ort.InferenceSession(ONNX_PATH)

# Get metadata
meta = session.get_modelmeta().custom_metadata_map
motion_length = int(meta.get('motion_length', 857))
joint_names = meta.get('joint_names', '').split(',')

print(f"Motion length: {motion_length} frames")
print(f"Joints: {len(joint_names)}")

# Extract motion for all timesteps
print(f"\nExtracting motion data...")
motion_data = []

# Create dummy observation (not used for motion extraction, only time_step matters)
obs = np.zeros(154, dtype=np.float32)

for timestep in range(motion_length):
    if timestep % 100 == 0:
        print(f"  Frame {timestep}/{motion_length}...")

    inputs = {
        "obs": obs.reshape(1, -1),
        "time_step": np.array([[float(timestep)]], dtype=np.float32)
    }

    outputs = session.run(
        ["actions", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w"],
        inputs
    )

    joint_pos = outputs[1].squeeze()  # Shape: (29,)

    # Create row with frame number and joint positions
    row = {'frame': timestep}
    for i, joint_name in enumerate(joint_names):
        row[joint_name] = joint_pos[i]

    motion_data.append(row)

# Create DataFrame and save
df = pd.DataFrame(motion_data)
Path(OUTPUT_CSV).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_CSV, index=False)

print(f"\n✅ Saved motion to: {OUTPUT_CSV}")
print(f"   Frames: {len(df)}")
print(f"   Columns: {list(df.columns)}")
print("=" * 80)
