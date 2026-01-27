#!/usr/bin/env python3
"""
===============================================================================
MOVIN 3D Real-time Capture Script
===============================================================================

Real-time motion capture receiver with Viser preview and PKL recording.

FEATURES:
---------
- MocapReceiver for OSC/UDP reception (default port 11235)
- Retargeter for human → G1 robot motion mapping
- Viser server for browser-based 3D preview
- Recording to PKL format with configurable duration
- Status output compatible with ProcessManager streaming

USAGE:
------
From command line:
  python capture_movin_realtime.py --output my_capture --duration 10

From GUI:
  Called by mjlab_gui.py Motion Capture tab

OUTPUT FORMAT (PKL):
-------------------
{
    'fps': capture_fps,
    'root_pos': np.array((n_frames, 3)),
    'root_rot': np.array((n_frames, 4)),  # xyzw quaternion
    'dof_pos': np.array((n_frames, 29)),  # G1 joint angles
    'metadata': {
        'capture_date': timestamp,
        'human_height': float,
        'source': 'movin_realtime'
    }
}

DEPENDENCIES:
-------------
- movin_sdk_python (MocapReceiver, Retargeter)
- viser (web 3D visualization)
- mujoco (physics simulation)
- numpy

===============================================================================
"""

import sys
import argparse
import pickle
import time
import signal
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict
import numpy as np

# MOVIN SDK imports
try:
    from movin_sdk_python.mocap_receiver import MocapReceiver
    from movin_sdk_python.retargeter import Retargeter
    MOVIN_SDK_AVAILABLE = True
except ImportError:
    MOVIN_SDK_AVAILABLE = False
    print("⚠️  movin_sdk_python not installed. Install from MOVIN3D GitHub.")

# Viser for web visualization
try:
    import viser
    import viser.transforms as vtf
    VISER_AVAILABLE = True
except ImportError:
    VISER_AVAILABLE = False
    print("⚠️  viser not installed. Run: pip install viser")

# MuJoCo for robot model
try:
    import mujoco as mj
    MUJOCO_AVAILABLE = True
except ImportError:
    MUJOCO_AVAILABLE = False
    print("⚠️  mujoco not installed. Run: pip install mujoco")


class MovinViserPreview:
    """Real-time mocap preview using Viser web visualization."""

    def __init__(self, port: int = 8082, robot_type: str = "unitree_g1"):
        """
        Initialize the Viser preview server.

        Args:
            port: HTTP port for Viser web interface
            robot_type: Robot type for visualization ("unitree_g1" or "unitree_g1_with_hands")
        """
        if not VISER_AVAILABLE:
            raise RuntimeError("viser not installed")
        if not MUJOCO_AVAILABLE:
            raise RuntimeError("mujoco not installed")

        self.port = port
        self.robot_type = robot_type
        self.frame_count = 0
        self.last_update_time = time.time()
        self.fps = 0.0

        # Start Viser server
        self.server = viser.ViserServer(host="0.0.0.0", port=port)
        print(f"🌐 Viser preview server starting on http://localhost:{port}")

        # Load robot model from movin_sdk_python assets
        self._load_robot_model()

        # Setup scene
        self._setup_scene()

        # Setup GUI controls
        self._setup_gui()

    def _load_robot_model(self):
        """Load the MuJoCo robot model."""
        # Get robot XML from movin_sdk_python package
        import movin_sdk_python
        package_path = Path(movin_sdk_python.__file__).parent

        if self.robot_type == "unitree_g1_with_hands":
            xml_path = package_path / "retargeter" / "assets" / "unitree_g1" / "g1_mocap_29dof_with_hands.xml"
        else:
            xml_path = package_path / "retargeter" / "assets" / "unitree_g1" / "g1_mocap_29dof.xml"

        if not xml_path.exists():
            raise FileNotFoundError(f"Robot XML not found: {xml_path}")

        self.model = mj.MjModel.from_xml_path(str(xml_path))
        self.data = mj.MjData(self.model)

        # Pre-cache pelvis body ID for camera tracking
        self.pelvis_id = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "pelvis")

        print(f"✅ Loaded robot model: {self.robot_type}")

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

        # Add world frame
        self.server.scene.add_frame(
            "/world_frame",
            axes_length=0.3,
            axes_radius=0.01,
        )

        # Create robot visualization using simple geometries
        self._create_robot_meshes()

    def _create_robot_meshes(self):
        """Create simple mesh representations for the robot."""
        # For now, use simple spheres at key body positions
        # In a full implementation, would use actual robot mesh geometries

        self.body_handles = {}

        # Main body parts to visualize
        body_parts = [
            ("pelvis", 0.08, (0.3, 0.5, 0.8)),
            ("torso_link", 0.1, (0.3, 0.5, 0.8)),
            ("head_link", 0.06, (0.8, 0.6, 0.5)),
            # Left leg
            ("left_hip_roll_link", 0.04, (0.2, 0.6, 0.3)),
            ("left_knee_link", 0.04, (0.2, 0.6, 0.3)),
            ("left_ankle_roll_link", 0.03, (0.2, 0.6, 0.3)),
            # Right leg
            ("right_hip_roll_link", 0.04, (0.2, 0.6, 0.3)),
            ("right_knee_link", 0.04, (0.2, 0.6, 0.3)),
            ("right_ankle_roll_link", 0.03, (0.2, 0.6, 0.3)),
            # Left arm
            ("left_shoulder_roll_link", 0.03, (0.6, 0.3, 0.3)),
            ("left_elbow_link", 0.025, (0.6, 0.3, 0.3)),
            ("left_wrist_yaw_link", 0.02, (0.6, 0.3, 0.3)),
            # Right arm
            ("right_shoulder_roll_link", 0.03, (0.6, 0.3, 0.3)),
            ("right_elbow_link", 0.025, (0.6, 0.3, 0.3)),
            ("right_wrist_yaw_link", 0.02, (0.6, 0.3, 0.3)),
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

    def _setup_gui(self):
        """Setup GUI controls in Viser."""
        with self.server.gui.add_folder("📹 Capture Status"):
            self.status_text = self.server.gui.add_text(
                "Status",
                initial_value="⏳ Waiting for MOVIN data...",
                disabled=True,
            )
            self.frame_counter = self.server.gui.add_number(
                "Frames",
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
        Update robot pose from retargeted mocap data.

        Args:
            qpos: Robot joint positions (7 + 29 = 36 values)
                  qpos[:3] = root position (x, y, z)
                  qpos[3:7] = root orientation (w, x, y, z quaternion)
                  qpos[7:] = joint angles
        """
        if len(qpos) < 7:
            return

        # Update MuJoCo data
        self.data.qpos[:len(qpos)] = qpos
        mj.mj_forward(self.model, self.data)

        # Update body positions in Viser
        for body_name, (handle, body_id) in self.body_handles.items():
            pos = self.data.xpos[body_id].copy()
            quat = self.data.xquat[body_id].copy()  # (w, x, y, z)

            # Convert to Viser coordinate system
            # Viser uses (x, y, z) with Y up, MuJoCo uses Z up
            viser_pos = (float(pos[0]), float(pos[2]), float(-pos[1]))

            # Convert quaternion for Y-up
            viser_quat = (float(quat[0]), float(quat[1]), float(quat[3]), float(-quat[2]))

            handle.position = viser_pos
            handle.wxyz = viser_quat

        # Update frame counter and FPS
        self.frame_count += 1
        now = time.time()
        dt = now - self.last_update_time
        if dt >= 1.0:
            self.fps = self.frame_count / dt
            self.frame_count = 0
            self.last_update_time = now
            self.fps_display.value = round(self.fps, 1)

        self.frame_counter.value = self.frame_counter.value + 1

    def set_status(self, status: str):
        """Update the status text in GUI."""
        self.status_text.value = status

    def close(self):
        """Close the Viser server."""
        pass  # Viser handles cleanup automatically


class MovinCapture:
    """MOVIN real-time capture with Viser preview and PKL recording."""

    def __init__(
        self,
        osc_port: int = 11235,
        human_height: float = 1.75,
        robot_type: str = "unitree_g1",
        preview_port: int = 8082,
        enable_preview: bool = True,
    ):
        """
        Initialize MOVIN capture.

        Args:
            osc_port: UDP port for OSC mocap data (default 11235)
            human_height: Human height in meters for scaling (default 1.75)
            robot_type: Robot type for retargeting ("unitree_g1" or "unitree_g1_with_hands")
            preview_port: HTTP port for Viser preview (default 8082)
            enable_preview: Enable Viser preview visualization
        """
        if not MOVIN_SDK_AVAILABLE:
            raise RuntimeError("movin_sdk_python not installed")

        self.osc_port = osc_port
        self.human_height = human_height
        self.robot_type = robot_type
        self.preview_port = preview_port
        self.enable_preview = enable_preview

        self.running = False
        self.recording = False
        self.recorded_frames: List[Dict] = []
        self.capture_fps = 60  # Assumed capture rate

        # Initialize components
        print("🎯 Initializing MOVIN Capture...")
        print(f"   OSC Port: {osc_port}")
        print(f"   Human Height: {human_height}m")
        print(f"   Robot Type: {robot_type}")

        # MocapReceiver for OSC data
        self.receiver = MocapReceiver(port=osc_port)

        # Retargeter for human → robot mapping
        self.retargeter = Retargeter(
            robot_type=robot_type,
            human_height=human_height,
            verbose=False,
        )

        # Viser preview (optional)
        self.preview: Optional[MovinViserPreview] = None
        if enable_preview and VISER_AVAILABLE:
            try:
                self.preview = MovinViserPreview(port=preview_port, robot_type=robot_type)
            except Exception as e:
                print(f"⚠️  Preview disabled: {e}")
                self.preview = None

        print("✅ MOVIN Capture initialized")

    def start(self):
        """Start receiving mocap data."""
        self.running = True
        self.receiver.start()
        print("▶️  Capture started - waiting for MOVIN data...")
        if self.preview:
            self.preview.set_status("🔄 Receiving...")

    def stop(self):
        """Stop receiving mocap data."""
        self.running = False
        self.receiver.stop()
        print("⏹️  Capture stopped")

    def start_recording(self):
        """Start recording frames to memory."""
        self.recording = True
        self.recorded_frames = []
        print("🔴 Recording started...")
        if self.preview:
            self.preview.set_status("🔴 RECORDING")

    def stop_recording(self) -> List[Dict]:
        """Stop recording and return recorded frames."""
        self.recording = False
        frames = self.recorded_frames
        self.recorded_frames = []
        print(f"⏹️  Recording stopped: {len(frames)} frames captured")
        if self.preview:
            self.preview.set_status("⏸️  Recording stopped")
        return frames

    def process_frame(self) -> Optional[np.ndarray]:
        """
        Process a single mocap frame.

        Returns:
            Robot qpos array if frame available, None otherwise
        """
        frame = self.receiver.get_latest_frame()
        if frame is None:
            return None

        # Process mocap frame for retargeting
        mocap_data = self.retargeter.process_mocap_frame(frame['bones'])

        # Retarget to robot
        qpos = self.retargeter.retarget(mocap_data, offset_to_ground=True)

        # Update preview
        if self.preview:
            self.preview.update(qpos)

        # Record if recording
        if self.recording:
            self.recorded_frames.append({
                'timestamp': time.time(),
                'frame_idx': frame['frame_idx'],
                'qpos': qpos.copy(),
            })
            # Print progress every 60 frames
            if len(self.recorded_frames) % 60 == 0:
                print(f"   📹 Recorded {len(self.recorded_frames)} frames...")

        return qpos

    def save_recording(self, output_path: str, fps: int = 60) -> bool:
        """
        Save recorded frames to PKL file.

        Args:
            output_path: Output PKL file path
            fps: Recording FPS (for playback)

        Returns:
            True if successful
        """
        if not self.recorded_frames:
            print("❌ No frames to save")
            return False

        # Extract data arrays
        num_frames = len(self.recorded_frames)
        root_pos = np.zeros((num_frames, 3))
        root_rot = np.zeros((num_frames, 4))
        dof_pos = np.zeros((num_frames, 29))

        for i, frame in enumerate(self.recorded_frames):
            qpos = frame['qpos']
            root_pos[i] = qpos[:3]
            root_rot[i] = qpos[3:7]  # wxyz quaternion
            if len(qpos) > 7:
                dof_pos[i] = qpos[7:36]

        # Convert quaternion from wxyz to xyzw for consistency with Motion-Player-ROS
        root_rot_xyzw = np.column_stack([
            root_rot[:, 1],  # x
            root_rot[:, 2],  # y
            root_rot[:, 3],  # z
            root_rot[:, 0],  # w
        ])

        # Create PKL data
        pkl_data = {
            'fps': fps,
            'root_pos': root_pos,
            'root_rot': root_rot_xyzw,
            'dof_pos': dof_pos,
            'metadata': {
                'capture_date': datetime.now().isoformat(),
                'human_height': self.human_height,
                'robot_type': self.robot_type,
                'source': 'movin_realtime',
                'osc_port': self.osc_port,
            }
        }

        # Save to file
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'wb') as f:
            pickle.dump(pkl_data, f)

        print(f"💾 Saved recording to: {output_path}")
        print(f"   Frames: {num_frames}")
        print(f"   Duration: {num_frames/fps:.2f}s")
        print(f"   FPS: {fps}")

        return True


def run_capture(
    output: Optional[str] = None,
    duration: float = 0,
    port: int = 11235,
    human_height: float = 1.75,
    robot_type: str = "unitree_g1",
    preview_port: int = 8082,
    preview_only: bool = False,
    no_preview: bool = False,
):
    """
    Run MOVIN capture session.

    Args:
        output: Output PKL path (None for preview-only)
        duration: Recording duration in seconds (0 = until interrupted)
        port: OSC listening port
        human_height: Human height in meters
        robot_type: Robot type
        preview_port: Viser preview port
        preview_only: Run preview without recording
        no_preview: Disable Viser preview
    """
    print("=" * 60)
    print("🎯 MOVIN 3D Real-time Capture")
    print("=" * 60)

    # Initialize capture
    capture = MovinCapture(
        osc_port=port,
        human_height=human_height,
        robot_type=robot_type,
        preview_port=preview_port,
        enable_preview=not no_preview,
    )

    # Setup signal handler for graceful shutdown
    stop_requested = [False]

    def signal_handler(signum, frame):
        print("\n⏹️  Stop signal received...")
        stop_requested[0] = True

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Start capture
    capture.start()

    # Start recording if output specified and not preview-only
    if output and not preview_only:
        capture.start_recording()
        print(f"📁 Output: {output}")
        if duration > 0:
            print(f"⏱️  Duration: {duration}s")
        else:
            print("⏱️  Duration: Until stopped (Ctrl+C)")

    print()
    print("📡 Waiting for MOVIN data on UDP port", port)
    if not no_preview:
        print(f"🌐 Preview: http://localhost:{preview_port}")
    print()
    print("Press Ctrl+C to stop...")
    print()

    # Main capture loop
    start_time = time.time()
    frame_count = 0
    last_status_time = time.time()

    try:
        while not stop_requested[0]:
            # Process frame
            qpos = capture.process_frame()

            if qpos is not None:
                frame_count += 1

            # Check duration limit
            if duration > 0 and output and not preview_only:
                elapsed = time.time() - start_time
                if elapsed >= duration:
                    print(f"\n⏱️  Duration reached ({duration}s)")
                    break

            # Status update every second
            now = time.time()
            if now - last_status_time >= 1.0:
                recv_rate = capture.receiver.get_receive_rate()
                if output and not preview_only:
                    recorded = len(capture.recorded_frames)
                    print(f"   📹 Frames: {recorded} | Recv: {recv_rate:.1f} Hz")
                else:
                    print(f"   👁️  Preview mode | Recv: {recv_rate:.1f} Hz")
                last_status_time = now

            # Small sleep to prevent CPU spinning
            time.sleep(0.001)

    except KeyboardInterrupt:
        print("\n⏹️  Capture interrupted")

    finally:
        # Stop and save
        if output and not preview_only:
            frames = capture.stop_recording()
            if frames:
                capture.save_recording(output, fps=60)
            else:
                print("⚠️  No frames recorded")

        capture.stop()

    print()
    print("=" * 60)
    print("✅ Capture session complete")
    print("=" * 60)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="MOVIN 3D Real-time Capture with Viser Preview",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Preview only (no recording)
  python capture_movin_realtime.py --preview-only

  # Record for 10 seconds
  python capture_movin_realtime.py --output capture --duration 10

  # Record until stopped (Ctrl+C)
  python capture_movin_realtime.py --output my_motion

  # Custom OSC port and human height
  python capture_movin_realtime.py --output dance --port 11236 --human-height 1.65
        """
    )

    parser.add_argument(
        "--output", "-o",
        help="Output PKL filename (saved to app/datasets/movin/)"
    )
    parser.add_argument(
        "--duration", "-d",
        type=float,
        default=0,
        help="Recording duration in seconds (0 = until stopped)"
    )
    parser.add_argument(
        "--port", "-p",
        type=int,
        default=11235,
        help="OSC listening port (default: 11235)"
    )
    parser.add_argument(
        "--human-height",
        type=float,
        default=1.75,
        help="Human height in meters for scaling (default: 1.75)"
    )
    parser.add_argument(
        "--robot-type",
        choices=["unitree_g1", "unitree_g1_with_hands"],
        default="unitree_g1",
        help="Robot type for retargeting (default: unitree_g1)"
    )
    parser.add_argument(
        "--preview-port",
        type=int,
        default=8082,
        help="Viser preview HTTP port (default: 8082)"
    )
    parser.add_argument(
        "--preview-only",
        action="store_true",
        help="Run preview without recording"
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Disable Viser preview visualization"
    )

    args = parser.parse_args()

    # Validate arguments
    if not args.output and not args.preview_only:
        print("⚠️  No output specified. Running in preview-only mode.")
        args.preview_only = True

    # Create output path
    output_path = None
    if args.output and not args.preview_only:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        safe_name = args.output.replace(" ", "_").replace("/", "_")
        output_path = f"app/datasets/movin/{safe_name}_{timestamp}.pkl"

    # Run capture
    run_capture(
        output=output_path,
        duration=args.duration,
        port=args.port,
        human_height=args.human_height,
        robot_type=args.robot_type,
        preview_port=args.preview_port,
        preview_only=args.preview_only,
        no_preview=args.no_preview,
    )


if __name__ == "__main__":
    main()
