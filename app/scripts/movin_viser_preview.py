#!/usr/bin/env python3
"""
===============================================================================
MOVIN Viser Preview Server
===============================================================================

Reusable Viser-based 3D visualization for MOVIN mocap data.

This module provides the MovinViserPreview class for real-time visualization
of retargeted robot motion in a web browser. It can be used standalone or
integrated into other capture/playback workflows.

FEATURES:
---------
- Web-based 3D visualization using Viser
- Real-time robot pose updates from qpos arrays
- PKL file playback with speed control
- Ground plane and world frame reference
- FPS and frame counter display

USAGE:
------
Standalone playback:
  python movin_viser_preview.py --pkl-file motion.pkl

As a module:
  from movin_viser_preview import MovinViserPreview

  preview = MovinViserPreview(port=8082)
  preview.update(qpos)  # Update robot pose
  preview.close()

DEPENDENCIES:
-------------
- viser
- mujoco
- numpy

===============================================================================
"""

import sys
import argparse
import pickle
import time
from pathlib import Path
from typing import Optional, Dict, Tuple
import numpy as np

# Viser for web visualization
try:
    import viser
    import viser.transforms as vtf
    VISER_AVAILABLE = True
except ImportError:
    VISER_AVAILABLE = False

# MuJoCo for robot model
try:
    import mujoco as mj
    MUJOCO_AVAILABLE = True
except ImportError:
    MUJOCO_AVAILABLE = False


class MovinViserPreview:
    """
    Real-time mocap preview using Viser web visualization.

    Provides a web-based 3D interface for viewing retargeted robot motion.
    The robot is visualized using simple geometric shapes at body positions
    derived from MuJoCo forward kinematics.

    Example:
        preview = MovinViserPreview(port=8082, robot_type="unitree_g1")

        # In your capture/playback loop:
        while running:
            qpos = get_robot_pose()  # Get 36-element qpos array
            preview.update(qpos)
            preview.set_status("Recording...")

        preview.close()
    """

    def __init__(self, port: int = 8082, robot_type: str = "unitree_g1"):
        """
        Initialize the Viser preview server.

        Args:
            port: HTTP port for Viser web interface
            robot_type: Robot type for visualization
                - "unitree_g1": Standard 29-DOF G1
                - "unitree_g1_with_hands": G1 with hand joints
        """
        if not VISER_AVAILABLE:
            raise RuntimeError("viser not installed. Run: pip install viser")
        if not MUJOCO_AVAILABLE:
            raise RuntimeError("mujoco not installed. Run: pip install mujoco")

        self.port = port
        self.robot_type = robot_type
        self.frame_count = 0
        self.total_frames = 0
        self.last_update_time = time.time()
        self.fps = 0.0
        self._fps_frame_count = 0

        # Start Viser server
        self.server = viser.ViserServer(host="0.0.0.0", port=port)
        print(f"🌐 Viser preview server: http://localhost:{port}")

        # Load robot model from movin_sdk_python assets
        self._load_robot_model()

        # Setup scene
        self._setup_scene()

        # Setup GUI controls
        self._setup_gui()

    def _load_robot_model(self):
        """Load the MuJoCo robot model."""
        # Get robot XML from movin_sdk_python package
        try:
            import movin_sdk_python
            package_path = Path(movin_sdk_python.__file__).parent

            if self.robot_type == "unitree_g1_with_hands":
                xml_path = package_path / "retargeter" / "assets" / "unitree_g1" / "g1_mocap_29dof_with_hands.xml"
            else:
                xml_path = package_path / "retargeter" / "assets" / "unitree_g1" / "g1_mocap_29dof.xml"

            if not xml_path.exists():
                raise FileNotFoundError(f"Robot XML not found: {xml_path}")

            self.model = mj.MjModel.from_xml_path(str(xml_path))

        except ImportError:
            # Fallback: try to find XML in common locations
            fallback_paths = [
                Path.home() / ".local/lib/python3.10/site-packages/movin_sdk_python/retargeter/assets/unitree_g1/g1_mocap_29dof.xml",
                Path("~/.local/share/movin_sdk/g1_mocap_29dof.xml").expanduser(),
            ]
            for path in fallback_paths:
                if path.exists():
                    self.model = mj.MjModel.from_xml_path(str(path))
                    break
            else:
                raise FileNotFoundError("Could not find robot XML. Install movin_sdk_python.")

        self.data = mj.MjData(self.model)

        # Pre-cache pelvis body ID for camera tracking
        self.pelvis_id = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "pelvis")

        print(f"✅ Loaded robot model: {self.robot_type} ({self.model.nq} qpos, {self.model.nv} dof)")

    def _setup_scene(self):
        """Setup the 3D scene with ground plane and lighting."""
        # Add ground grid
        self.server.scene.add_grid(
            "/ground",
            width=10.0,
            height=10.0,
            width_segments=20,
            height_segments=20,
            plane="xz",
            cell_color=(180, 180, 180),
            section_color=(100, 100, 100),
        )

        # Add world frame axes
        self.server.scene.add_frame(
            "/world_frame",
            axes_length=0.3,
            axes_radius=0.01,
        )

        # Create robot visualization using simple geometries
        self._create_robot_meshes()

    def _create_robot_meshes(self):
        """Create simple mesh representations for the robot bodies."""
        self.body_handles: Dict[str, Tuple] = {}

        # Define body parts with radius and color
        # Format: (body_name, sphere_radius, rgb_color)
        body_parts = [
            # Torso
            ("pelvis", 0.08, (0.3, 0.5, 0.8)),
            ("torso_link", 0.1, (0.3, 0.5, 0.8)),
            ("head_link", 0.06, (0.8, 0.6, 0.5)),
            # Left leg
            ("left_hip_pitch_link", 0.035, (0.2, 0.6, 0.3)),
            ("left_hip_roll_link", 0.04, (0.2, 0.6, 0.3)),
            ("left_hip_yaw_link", 0.035, (0.2, 0.6, 0.3)),
            ("left_knee_link", 0.04, (0.2, 0.6, 0.3)),
            ("left_ankle_pitch_link", 0.03, (0.2, 0.6, 0.3)),
            ("left_ankle_roll_link", 0.035, (0.2, 0.6, 0.3)),
            # Right leg
            ("right_hip_pitch_link", 0.035, (0.2, 0.6, 0.3)),
            ("right_hip_roll_link", 0.04, (0.2, 0.6, 0.3)),
            ("right_hip_yaw_link", 0.035, (0.2, 0.6, 0.3)),
            ("right_knee_link", 0.04, (0.2, 0.6, 0.3)),
            ("right_ankle_pitch_link", 0.03, (0.2, 0.6, 0.3)),
            ("right_ankle_roll_link", 0.035, (0.2, 0.6, 0.3)),
            # Left arm
            ("left_shoulder_pitch_link", 0.03, (0.6, 0.3, 0.3)),
            ("left_shoulder_roll_link", 0.035, (0.6, 0.3, 0.3)),
            ("left_shoulder_yaw_link", 0.03, (0.6, 0.3, 0.3)),
            ("left_elbow_link", 0.03, (0.6, 0.3, 0.3)),
            ("left_wrist_roll_link", 0.02, (0.6, 0.3, 0.3)),
            ("left_wrist_pitch_link", 0.02, (0.6, 0.3, 0.3)),
            ("left_wrist_yaw_link", 0.025, (0.6, 0.3, 0.3)),
            # Right arm
            ("right_shoulder_pitch_link", 0.03, (0.6, 0.3, 0.3)),
            ("right_shoulder_roll_link", 0.035, (0.6, 0.3, 0.3)),
            ("right_shoulder_yaw_link", 0.03, (0.6, 0.3, 0.3)),
            ("right_elbow_link", 0.03, (0.6, 0.3, 0.3)),
            ("right_wrist_roll_link", 0.02, (0.6, 0.3, 0.3)),
            ("right_wrist_pitch_link", 0.02, (0.6, 0.3, 0.3)),
            ("right_wrist_yaw_link", 0.025, (0.6, 0.3, 0.3)),
        ]

        for body_name, radius, color in body_parts:
            body_id = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, body_name)
            if body_id >= 0:
                handle = self.server.scene.add_icosphere(
                    f"/robot/{body_name}",
                    radius=radius,
                    color=color,
                )
                self.body_handles[body_name] = (handle, body_id)

        print(f"   Created {len(self.body_handles)} body visualizations")

    def _setup_gui(self):
        """Setup GUI controls in Viser."""
        with self.server.gui.add_folder("📹 Status"):
            self.status_text = self.server.gui.add_text(
                "Status",
                initial_value="⏳ Waiting...",
                disabled=True,
            )
            self.frame_counter_gui = self.server.gui.add_number(
                "Frame",
                initial_value=0,
                disabled=True,
            )
            self.fps_display = self.server.gui.add_number(
                "FPS",
                initial_value=0.0,
                disabled=True,
                step=0.1,
            )

    def update(self, qpos: np.ndarray):
        """
        Update robot pose from qpos array.

        Args:
            qpos: Robot joint positions array
                  qpos[:3] = root position (x, y, z)
                  qpos[3:7] = root orientation (w, x, y, z quaternion)
                  qpos[7:] = joint angles (29 for G1)
        """
        if len(qpos) < 7:
            return

        # Update MuJoCo data
        n = min(len(qpos), self.model.nq)
        self.data.qpos[:n] = qpos[:n]
        mj.mj_forward(self.model, self.data)

        # Update body positions in Viser
        for body_name, (handle, body_id) in self.body_handles.items():
            pos = self.data.xpos[body_id].copy()
            quat = self.data.xquat[body_id].copy()  # (w, x, y, z)

            # Convert MuJoCo (Z-up) to Viser (Y-up) coordinate system
            viser_pos = (float(pos[0]), float(pos[2]), float(-pos[1]))

            # Convert quaternion for Y-up
            # MuJoCo: Z-up, Viser: Y-up
            viser_quat = (float(quat[0]), float(quat[1]), float(quat[3]), float(-quat[2]))

            handle.position = viser_pos
            handle.wxyz = viser_quat

        # Update frame counter and FPS
        self.frame_count += 1
        self.total_frames += 1
        self._fps_frame_count += 1

        now = time.time()
        dt = now - self.last_update_time
        if dt >= 1.0:
            self.fps = self._fps_frame_count / dt
            self._fps_frame_count = 0
            self.last_update_time = now
            self.fps_display.value = round(self.fps, 1)

        self.frame_counter_gui.value = self.total_frames

    def set_status(self, status: str):
        """Update the status text in GUI."""
        self.status_text.value = status

    def reset_frame_count(self):
        """Reset the total frame counter."""
        self.total_frames = 0
        self.frame_count = 0
        self.frame_counter_gui.value = 0

    def close(self):
        """Close the Viser server."""
        # Viser handles cleanup automatically
        pass


def playback_pkl(pkl_path: str, port: int = 8082, speed: float = 1.0, loop: bool = False):
    """
    Playback a PKL file with Viser visualization.

    Args:
        pkl_path: Path to PKL file
        port: Viser HTTP port
        speed: Playback speed multiplier (1.0 = normal)
        loop: Loop playback indefinitely
    """
    print("=" * 60)
    print("🎬 MOVIN PKL Playback")
    print("=" * 60)

    # Load PKL file
    print(f"📂 Loading: {pkl_path}")
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    # Extract motion data
    fps = data.get('fps', 60)
    root_pos = data['root_pos']
    root_rot = data['root_rot']
    dof_pos = data['dof_pos']

    num_frames = len(root_pos)
    duration = num_frames / fps

    print(f"   Frames: {num_frames}")
    print(f"   FPS: {fps}")
    print(f"   Duration: {duration:.2f}s")
    print()

    # Determine robot type from metadata
    metadata = data.get('metadata', {})
    robot_type = metadata.get('robot_type', 'unitree_g1')

    # Initialize preview
    preview = MovinViserPreview(port=port, robot_type=robot_type)
    preview.set_status(f"Playing: {Path(pkl_path).name}")

    print(f"🌐 Preview: http://localhost:{port}")
    print()
    print("Press Ctrl+C to stop...")
    print()

    # Playback loop
    frame_dt = 1.0 / (fps * speed)

    try:
        while True:
            for i in range(num_frames):
                start_time = time.time()

                # Build qpos array
                pos = root_pos[i]
                rot = root_rot[i]  # xyzw format in PKL
                joints = dof_pos[i]

                # Convert quaternion from xyzw to wxyz for MuJoCo
                rot_wxyz = np.array([rot[3], rot[0], rot[1], rot[2]])

                qpos = np.concatenate([pos, rot_wxyz, joints])
                preview.update(qpos)

                # Wait for next frame
                elapsed = time.time() - start_time
                sleep_time = frame_dt - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

            if not loop:
                break

            # Reset for loop
            preview.reset_frame_count()
            preview.set_status(f"Looping: {Path(pkl_path).name}")

    except KeyboardInterrupt:
        print("\n⏹️  Playback stopped")

    preview.close()
    print("✅ Playback complete")


def main():
    """Main entry point for standalone PKL playback."""
    parser = argparse.ArgumentParser(
        description="MOVIN PKL Playback with Viser Visualization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Play a PKL file
  python movin_viser_preview.py --pkl-file motion.pkl

  # Play at 2x speed
  python movin_viser_preview.py --pkl-file motion.pkl --speed 2.0

  # Loop playback
  python movin_viser_preview.py --pkl-file motion.pkl --loop
        """
    )

    parser.add_argument(
        "--pkl-file", "-f",
        required=True,
        help="PKL file to play back"
    )
    parser.add_argument(
        "--port", "-p",
        type=int,
        default=8082,
        help="Viser HTTP port (default: 8082)"
    )
    parser.add_argument(
        "--speed", "-s",
        type=float,
        default=1.0,
        help="Playback speed multiplier (default: 1.0)"
    )
    parser.add_argument(
        "--loop", "-l",
        action="store_true",
        help="Loop playback indefinitely"
    )

    args = parser.parse_args()

    if not Path(args.pkl_file).exists():
        print(f"❌ File not found: {args.pkl_file}")
        sys.exit(1)

    playback_pkl(
        pkl_path=args.pkl_file,
        port=args.port,
        speed=args.speed,
        loop=args.loop,
    )


if __name__ == "__main__":
    main()
