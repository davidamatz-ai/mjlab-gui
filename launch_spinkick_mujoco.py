#!/usr/bin/env python3
"""
Kinematic playback of spinkick ONNX reference motion in MuJoCo
This version directly plays the reference motion without closed-loop policy control
"""
import sys
import numpy as np
import mujoco
import mujoco.viewer
import onnxruntime as ort
from pathlib import Path

# Paths
ONNX_PATH = "external/RoboJuDo/assets/models/g1/beyondmimic/spinkick_safe.onnx"
MODEL_PATH = "external/RoboJuDo/assets/robots/g1/g1_29dof_rev_1_0.xml"

print("=" * 80)
print("🤖 Spinkick Reference Motion Playback")
print("=" * 80)

# Load ONNX policy
print(f"Loading ONNX: {ONNX_PATH}")
session = ort.InferenceSession(ONNX_PATH)

# Get ONNX metadata
meta = session.get_modelmeta().custom_metadata_map
print(f"ONNX Model Metadata:")
for key, value in meta.items():
    if len(value) < 100:  # Only print short values
        print(f"  {key}: {value}")

# Parse metadata
def parse_floats(s):
    return np.array([float(item) for item in s.split(",")], dtype=np.float32)

def parse_strings(s):
    return [item for item in s.split(",")]

joint_names = parse_strings(meta["joint_names"])
default_joint_pos = parse_floats(meta["default_joint_pos"])
motion_length = int(meta.get("motion_length", "857"))

print(f"\nJoints: {len(joint_names)}")
print(f"Motion length: {motion_length} frames")

# Load MuJoCo model
print(f"\nLoading MuJoCo model: {MODEL_PATH}")
model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

# Extract full reference motion from ONNX
print(f"\n📊 Extracting reference motion from ONNX...")
motion_frames = []
obs_shape = session.get_inputs()[0].shape[1]
obs_dummy = np.zeros(obs_shape, dtype=np.float32)

for t in range(motion_length):
    ort_outputs = session.run(
        ["joint_pos", "joint_vel", "body_pos_w", "body_quat_w"],
        {
            "obs": obs_dummy.reshape(1, -1),
            "time_step": np.array([[float(t)]], dtype=np.float32)
        }
    )

    frame = {
        "joint_pos": ort_outputs[0].squeeze(),
        "joint_vel": ort_outputs[1].squeeze(),
        "body_pos_w": ort_outputs[2].squeeze(),
        "body_quat_w": ort_outputs[3].squeeze(),
    }
    motion_frames.append(frame)

    if t % 100 == 0:
        print(f"  Extracted frame {t}/{motion_length}")

print(f"✅ Extracted {len(motion_frames)} frames")

# Reset to initial state
mujoco.mj_resetData(model, data)

# Set initial joint positions
data.qpos[7:7+len(joint_names)] = motion_frames[0]["joint_pos"]
mujoco.mj_forward(model, data)

# Playback state
frame_idx = 0
paused = False

print(f"\n🎬 Starting playback...")
print(f"   Motion: {motion_length} frames")
print(f"   Controls:")
print(f"     - Space: Pause/Resume")
print(f"     - R: Reset")
print(f"     - ESC: Exit")
print("=" * 80)

def controller(model, data):
    global frame_idx

    if paused:
        return

    # Get current frame
    frame = motion_frames[frame_idx]

    # Set base (pelvis) position and orientation from reference motion
    # pelvis is body index 0
    pelvis_pos = frame["body_pos_w"][0]  # [x, y, z]
    pelvis_quat = frame["body_quat_w"][0]  # [w, x, y, z] in ONNX

    # Set base position
    data.qpos[0:3] = pelvis_pos

    # Set base orientation (MuJoCo uses [w, x, y, z] order same as ONNX)
    data.qpos[3:7] = pelvis_quat

    # Set joint positions directly (kinematic playback)
    data.qpos[7:7+len(joint_names)] = frame["joint_pos"]

    # Also set velocities for smoother motion
    data.qvel[6:6+len(joint_names)] = frame["joint_vel"]

    # Advance frame
    old_idx = frame_idx
    frame_idx = (frame_idx + 1) % len(motion_frames)

    # Print when looping
    if old_idx > 0 and frame_idx == 0:
        print(f"🔄 Motion looping (frame {old_idx} → 0)")

# Launch viewer
with mujoco.viewer.launch_passive(model, data) as viewer:
    # Set camera
    viewer.cam.distance = 4.0
    viewer.cam.elevation = -20
    viewer.cam.azimuth = 90

    # Run simulation
    step_count = 0
    while viewer.is_running():
        # Apply motion (every N steps to match frame rate)
        # Assuming 50 Hz motion and 500 Hz sim
        if step_count % 10 == 0:
            controller(model, data)

        # Forward kinematics (no dynamics)
        mujoco.mj_forward(model, data)

        # Sync viewer
        viewer.sync()

        step_count += 1

print("\n✅ Playback ended")
