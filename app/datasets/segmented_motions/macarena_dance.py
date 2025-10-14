#!/usr/bin/env python3
"""Generate macarena dance motion for Unitree G1."""

import numpy as np
from pathlib import Path

def generate_macarena_dance(num_frames=250):
    """
    Generate a macarena dance motion with realistic arm and body movements.

    The macarena has 4 main phases repeated:
    1. Arms forward
    2. Arms crossed
    3. Hands to head/shoulders
    4. Hands to hips with body rotation
    """

    # G1 format: x, y, z, qx, qy, qz, qw, joint1...joint29 (36 columns total)
    motion_data = np.zeros((num_frames, 36))

    # Time parameter for smooth animation (4 complete cycles over 250 frames)
    t = np.linspace(0, 4 * 2 * np.pi, num_frames)

    for i in range(num_frames):
        # Phase of the dance (0-4 for each complete macarena cycle)
        phase = (t[i] / (2 * np.pi)) % 1.0

        # Base position - standing with slight forward/back rock
        motion_data[i, 0] = 0.02 * np.sin(t[i])  # x - slight sway
        motion_data[i, 1] = 0.03 * np.cos(t[i] * 0.5)  # y - slight side sway
        motion_data[i, 2] = 0.77 + 0.01 * np.sin(t[i] * 2)  # z - slight bounce

        # Base orientation - body rotation for hip sway
        yaw = 0.15 * np.sin(t[i] * 0.5)  # Rotate body side to side
        pitch = 0.05 * np.sin(t[i])
        roll = 0.03 * np.cos(t[i])

        # Convert to quaternion (simplified, small angle approximation)
        motion_data[i, 3] = roll / 2  # qx
        motion_data[i, 4] = pitch / 2  # qy
        motion_data[i, 5] = yaw / 2  # qz
        motion_data[i, 6] = np.sqrt(1 - (roll/2)**2 - (pitch/2)**2 - (yaw/2)**2)  # qw

        # Left leg joints (7-12)
        # Hip yaw, roll, pitch, knee, ankle pitch, ankle roll
        motion_data[i, 7] = -0.05 + 0.03 * np.sin(t[i])  # Left hip yaw
        motion_data[i, 8] = 0.08 + 0.02 * np.cos(t[i])  # Left hip roll (stance)
        motion_data[i, 9] = 0.15 + 0.05 * np.sin(t[i] * 2)  # Left hip pitch
        motion_data[i, 10] = 0.30 + 0.08 * np.sin(t[i] * 2)  # Left knee
        motion_data[i, 11] = -0.15 - 0.04 * np.sin(t[i] * 2)  # Left ankle pitch
        motion_data[i, 12] = -0.05 * np.cos(t[i])  # Left ankle roll

        # Right leg joints (13-18)
        motion_data[i, 13] = -motion_data[i, 7]  # Right hip yaw (mirror)
        motion_data[i, 14] = -0.08 - 0.02 * np.cos(t[i])  # Right hip roll
        motion_data[i, 15] = motion_data[i, 9]  # Right hip pitch
        motion_data[i, 16] = motion_data[i, 10]  # Right knee
        motion_data[i, 17] = motion_data[i, 11]  # Right ankle pitch
        motion_data[i, 18] = -motion_data[i, 12]  # Right ankle roll

        # Torso/waist joints (19-21) - for body expressiveness
        motion_data[i, 19] = 0.08 * np.sin(t[i] * 0.5)  # Waist yaw
        motion_data[i, 20] = 0.04 * np.cos(t[i] * 0.5)  # Waist roll
        motion_data[i, 21] = 0.02 * np.sin(t[i])  # Waist pitch

        # LEFT ARM - Macarena sequence
        # Left shoulder pitch, roll, yaw, elbow, wrist pitch, wrist yaw
        if phase < 0.25:  # Phase 1: Right arm forward
            motion_data[i, 22] = 0.4 + 0.1 * np.sin(t[i] * 4)  # Shoulder pitch
            motion_data[i, 23] = 0.3  # Shoulder roll
            motion_data[i, 24] = -0.2  # Shoulder yaw
            motion_data[i, 25] = -0.5 - 0.1 * np.cos(t[i] * 4)  # Elbow (extended)
        elif phase < 0.5:  # Phase 2: Arm across body
            motion_data[i, 22] = 0.6 + 0.1 * np.sin(t[i] * 4)
            motion_data[i, 23] = -0.4  # Across body
            motion_data[i, 24] = 0.3
            motion_data[i, 25] = -0.8  # More bent
        elif phase < 0.75:  # Phase 3: Hand to shoulder
            motion_data[i, 22] = 1.2 + 0.1 * np.sin(t[i] * 4)
            motion_data[i, 23] = 0.6
            motion_data[i, 24] = -0.4
            motion_data[i, 25] = -1.4  # Very bent
        else:  # Phase 4: Hand to hip
            motion_data[i, 22] = 0.2 + 0.15 * np.sin(t[i] * 4)
            motion_data[i, 23] = 0.4
            motion_data[i, 24] = 0.2
            motion_data[i, 25] = -1.0

        motion_data[i, 26] = 0.1 * np.sin(t[i] * 3)  # Left wrist pitch
        motion_data[i, 27] = 0.05 * np.cos(t[i] * 3)  # Left wrist yaw

        # RIGHT ARM - Macarena sequence (slightly offset)
        # Right shoulder pitch, roll, yaw, elbow, wrist pitch, wrist yaw
        phase_offset = (phase + 0.125) % 1.0  # Offset for alternating motion

        if phase_offset < 0.25:  # Phase 1
            motion_data[i, 28] = 0.4 + 0.1 * np.sin(t[i] * 4 + np.pi/4)
            motion_data[i, 29] = -0.3  # Symmetric to left
            motion_data[i, 30] = 0.2
            motion_data[i, 31] = -0.5 - 0.1 * np.cos(t[i] * 4 + np.pi/4)
        elif phase_offset < 0.5:  # Phase 2
            motion_data[i, 28] = 0.6 + 0.1 * np.sin(t[i] * 4 + np.pi/4)
            motion_data[i, 29] = 0.4  # Across body (opposite)
            motion_data[i, 30] = -0.3
            motion_data[i, 31] = -0.8
        elif phase_offset < 0.75:  # Phase 3
            motion_data[i, 28] = 1.2 + 0.1 * np.sin(t[i] * 4 + np.pi/4)
            motion_data[i, 29] = -0.6
            motion_data[i, 30] = 0.4
            motion_data[i, 31] = -1.4
        else:  # Phase 4
            motion_data[i, 28] = 0.2 + 0.15 * np.sin(t[i] * 4 + np.pi/4)
            motion_data[i, 29] = -0.4
            motion_data[i, 30] = -0.2
            motion_data[i, 31] = -1.0

        motion_data[i, 32] = 0.1 * np.sin(t[i] * 3 + np.pi/4)  # Right wrist pitch
        motion_data[i, 33] = 0.05 * np.cos(t[i] * 3 + np.pi/4)  # Right wrist yaw

        # Head/neck (34-35) - slight head movement
        motion_data[i, 34] = 0.1 * np.sin(t[i] * 0.3)  # Head yaw
        motion_data[i, 35] = 0.05 * np.cos(t[i] * 0.5)  # Head pitch

    return motion_data

if __name__ == "__main__":
    from datetime import datetime

    print("🕺 Generating macarena dance motion...")
    motion_data = generate_macarena_dance(num_frames=250)

    # Save to CSV
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = Path("app/datasets/segmented_motions") / f"macarena_dance_{timestamp}.csv"

    np.savetxt(output_file, motion_data, delimiter=',', fmt='%.6f')

    print(f"✅ Generated macarena dance motion!")
    print(f"   File: {output_file}")
    print(f"   Frames: {len(motion_data)}")
    print(f"   Duration: {len(motion_data)/30:.2f}s @ 30 FPS")
    print(f"   Format: 36 columns (x,y,z, qx,qy,qz,qw, 29 joints)")
    print(f"\n💃 Dance features:")
    print(f"   - 4 complete macarena cycles")
    print(f"   - Arm movements: forward → across → shoulder → hip")
    print(f"   - Body sway and hip rotation")
    print(f"   - Alternating left/right arm motions")
