#!/usr/bin/env python3
"""
===============================================================================
ZED 2i Real-time Body Tracking with Viser Preview
===============================================================================

Real-time body tracking capture with live 3D visualization and PKL recording.

FEATURES:
---------
- Real-time body tracking with ZED SDK (BODY_34 or BODY_38 format)
- Viser server for browser-based 3D preview of both skeleton and robot
- Retargeting from human skeleton to G1 robot (29 DOF)
- Recording to PKL format compatible with MOVIN workflow
- Configurable FPS, resolution, and tracking model

REQUIREMENTS:
-------------
- ZED SDK 5.0+ installed (https://www.stereolabs.com/developers/release/)
- ZED 2i camera connected via USB 3.0
- Python ZED SDK bindings: pyzed

USAGE:
------
From command line:
  # Preview only
  python capture_zed_realtime.py --preview-only

  # Record for 10 seconds
  python capture_zed_realtime.py --output dance --duration 10

  # Record until stopped
  python capture_zed_realtime.py --output my_motion

OUTPUT FORMAT (PKL):
-------------------
{
    'fps': capture_fps,
    'root_pos': np.array((n_frames, 3)),
    'root_rot': np.array((n_frames, 4)),  # xyzw quaternion
    'dof_pos': np.array((n_frames, 29)),  # G1 joint angles
    'skeleton_data': {                     # Raw ZED skeleton
        'keypoints_3d': np.array((n_frames, 34, 3)),
        'orientations': np.array((n_frames, 34, 4)),
        'confidence': np.array((n_frames, 34)),
    },
    'metadata': {
        'capture_date': timestamp,
        'source': 'zed_realtime',
        'resolution': str,
        'tracking_model': str,
    }
}

===============================================================================
"""

import sys
import argparse
import pickle
import time
import signal
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Tuple
import numpy as np

# ZED SDK imports
try:
    import pyzed.sl as sl
    ZED_SDK_AVAILABLE = True
except ImportError:
    ZED_SDK_AVAILABLE = False
    print("⚠️  ZED SDK not installed. Install from: https://www.stereolabs.com/developers/release/")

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


# ZED BODY_34 keypoint indices (from ZED SDK documentation)
class ZEDBodyKeypoints:
    """ZED SDK BODY_34 keypoint indices."""
    PELVIS = 0
    SPINE_1 = 1  # Naval
    SPINE_2 = 2  # Chest
    NECK = 3
    HEAD = 4
    # Left leg
    LEFT_HIP = 5
    LEFT_KNEE = 6
    LEFT_ANKLE = 7
    LEFT_FOOT = 8
    # Right leg
    RIGHT_HIP = 9
    RIGHT_KNEE = 10
    RIGHT_ANKLE = 11
    RIGHT_FOOT = 12
    # Left arm
    LEFT_SHOULDER = 13
    LEFT_ELBOW = 14
    LEFT_WRIST = 15
    LEFT_HAND = 16
    LEFT_HAND_THUMB = 17
    LEFT_HAND_INDEX = 18
    LEFT_HAND_PINKY = 19
    # Right arm
    RIGHT_SHOULDER = 20
    RIGHT_ELBOW = 21
    RIGHT_WRIST = 22
    RIGHT_HAND = 23
    RIGHT_HAND_THUMB = 24
    RIGHT_HAND_INDEX = 25
    RIGHT_HAND_PINKY = 26
    # Additional points
    LEFT_EYE = 27
    RIGHT_EYE = 28
    NOSE = 29
    LEFT_EAR = 30
    RIGHT_EAR = 31
    LEFT_HEEL = 32
    RIGHT_HEEL = 33


# Skeleton bone connections for visualization
SKELETON_CONNECTIONS = [
    # Spine
    (ZEDBodyKeypoints.PELVIS, ZEDBodyKeypoints.SPINE_1),
    (ZEDBodyKeypoints.SPINE_1, ZEDBodyKeypoints.SPINE_2),
    (ZEDBodyKeypoints.SPINE_2, ZEDBodyKeypoints.NECK),
    (ZEDBodyKeypoints.NECK, ZEDBodyKeypoints.HEAD),
    # Left leg
    (ZEDBodyKeypoints.PELVIS, ZEDBodyKeypoints.LEFT_HIP),
    (ZEDBodyKeypoints.LEFT_HIP, ZEDBodyKeypoints.LEFT_KNEE),
    (ZEDBodyKeypoints.LEFT_KNEE, ZEDBodyKeypoints.LEFT_ANKLE),
    (ZEDBodyKeypoints.LEFT_ANKLE, ZEDBodyKeypoints.LEFT_FOOT),
    (ZEDBodyKeypoints.LEFT_ANKLE, ZEDBodyKeypoints.LEFT_HEEL),
    # Right leg
    (ZEDBodyKeypoints.PELVIS, ZEDBodyKeypoints.RIGHT_HIP),
    (ZEDBodyKeypoints.RIGHT_HIP, ZEDBodyKeypoints.RIGHT_KNEE),
    (ZEDBodyKeypoints.RIGHT_KNEE, ZEDBodyKeypoints.RIGHT_ANKLE),
    (ZEDBodyKeypoints.RIGHT_ANKLE, ZEDBodyKeypoints.RIGHT_FOOT),
    (ZEDBodyKeypoints.RIGHT_ANKLE, ZEDBodyKeypoints.RIGHT_HEEL),
    # Left arm
    (ZEDBodyKeypoints.SPINE_2, ZEDBodyKeypoints.LEFT_SHOULDER),
    (ZEDBodyKeypoints.LEFT_SHOULDER, ZEDBodyKeypoints.LEFT_ELBOW),
    (ZEDBodyKeypoints.LEFT_ELBOW, ZEDBodyKeypoints.LEFT_WRIST),
    (ZEDBodyKeypoints.LEFT_WRIST, ZEDBodyKeypoints.LEFT_HAND),
    # Right arm
    (ZEDBodyKeypoints.SPINE_2, ZEDBodyKeypoints.RIGHT_SHOULDER),
    (ZEDBodyKeypoints.RIGHT_SHOULDER, ZEDBodyKeypoints.RIGHT_ELBOW),
    (ZEDBodyKeypoints.RIGHT_ELBOW, ZEDBodyKeypoints.RIGHT_WRIST),
    (ZEDBodyKeypoints.RIGHT_WRIST, ZEDBodyKeypoints.RIGHT_HAND),
]


def quat_to_pitch(q):
    """Extract pitch (rotation around Y) from quaternion [w, x, y, z]."""
    w, x, y, z = q
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    return pitch


def quat_to_roll(q):
    """Extract roll (rotation around X) from quaternion [w, x, y, z]."""
    w, x, y, z = q
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x**2 + y**2))
    return roll


def quat_to_yaw(q):
    """Extract yaw (rotation around Z) from quaternion [w, x, y, z]."""
    w, x, y, z = q
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y**2 + z**2))
    return yaw


class ZEDViserPreview:
    """Real-time ZED body tracking preview using Viser web visualization."""

    def __init__(self, port: int = 8084, show_robot: bool = True, show_skeleton: bool = True):
        """
        Initialize the Viser preview server.

        Args:
            port: HTTP port for Viser web interface
            show_robot: Show retargeted robot visualization
            show_skeleton: Show human skeleton visualization
        """
        if not VISER_AVAILABLE:
            raise RuntimeError("viser not installed")

        self.port = port
        self.show_robot = show_robot
        self.show_skeleton = show_skeleton
        self.frame_count = 0
        self.total_frames = 0
        self.last_update_time = time.time()
        self.fps = 0.0
        self._fps_frame_count = 0

        # Start Viser server
        self.server = viser.ViserServer(host="0.0.0.0", port=port)
        print(f"🌐 Viser preview server: http://localhost:{port}")

        # Setup scene
        self._setup_scene()

        # Setup skeleton visualization
        if show_skeleton:
            self._setup_skeleton()

        # Setup robot visualization
        if show_robot and MUJOCO_AVAILABLE:
            self._setup_robot()

        # Setup GUI controls
        self._setup_gui()

    def _setup_scene(self):
        """Setup the 3D scene with ground plane."""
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

    def _setup_skeleton(self):
        """Setup human skeleton visualization."""
        self.joint_handles = {}
        self.bone_handles = {}

        # Create joint spheres
        for i in range(34):
            handle = self.server.scene.add_icosphere(
                f"/skeleton/joint_{i}",
                radius=0.03,
                color=(0.2, 0.8, 0.2),  # Green for skeleton
            )
            self.joint_handles[i] = handle

        # Create bone lines
        for i, (start, end) in enumerate(SKELETON_CONNECTIONS):
            # Use a thin cylinder for bones
            handle = self.server.scene.add_icosphere(
                f"/skeleton/bone_{i}",
                radius=0.015,
                color=(0.3, 0.7, 0.3),
            )
            self.bone_handles[i] = handle

    def _setup_robot(self):
        """Setup robot visualization using MuJoCo model."""
        # Load robot model from movin_sdk_python if available
        try:
            import movin_sdk_python
            package_path = Path(movin_sdk_python.__file__).parent
            xml_path = package_path / "retargeter" / "assets" / "unitree_g1" / "g1_mocap_29dof.xml"

            if xml_path.exists():
                self.model = mj.MjModel.from_xml_path(str(xml_path))
                self.data = mj.MjData(self.model)
                self._create_robot_meshes()
                print("✅ Robot model loaded for preview")
            else:
                self.model = None
                self.show_robot = False
                print("⚠️  Robot model not found, skeleton-only preview")
        except Exception as e:
            self.model = None
            self.show_robot = False
            print(f"⚠️  Could not load robot model: {e}")

    def _create_robot_meshes(self):
        """Create simple mesh representations for the robot bodies."""
        self.body_handles = {}

        body_parts = [
            ("pelvis", 0.06, (0.3, 0.5, 0.8)),
            ("torso_link", 0.08, (0.3, 0.5, 0.8)),
            ("left_hip_roll_link", 0.03, (0.2, 0.6, 0.3)),
            ("left_knee_link", 0.03, (0.2, 0.6, 0.3)),
            ("left_ankle_roll_link", 0.025, (0.2, 0.6, 0.3)),
            ("right_hip_roll_link", 0.03, (0.2, 0.6, 0.3)),
            ("right_knee_link", 0.03, (0.2, 0.6, 0.3)),
            ("right_ankle_roll_link", 0.025, (0.2, 0.6, 0.3)),
            ("left_shoulder_roll_link", 0.025, (0.6, 0.3, 0.3)),
            ("left_elbow_link", 0.02, (0.6, 0.3, 0.3)),
            ("left_wrist_yaw_link", 0.015, (0.6, 0.3, 0.3)),
            ("right_shoulder_roll_link", 0.025, (0.6, 0.3, 0.3)),
            ("right_elbow_link", 0.02, (0.6, 0.3, 0.3)),
            ("right_wrist_yaw_link", 0.015, (0.6, 0.3, 0.3)),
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
        with self.server.gui.add_folder("📹 ZED Tracking"):
            self.status_text = self.server.gui.add_text(
                "Status",
                initial_value="⏳ Waiting for camera...",
                disabled=True,
            )
            self.frame_counter_gui = self.server.gui.add_number(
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
            self.body_detected = self.server.gui.add_text(
                "Body",
                initial_value="Not detected",
                disabled=True,
            )

    def update_skeleton(self, keypoints_3d: np.ndarray, confidence: np.ndarray):
        """
        Update skeleton visualization from ZED body tracking data.

        Args:
            keypoints_3d: (34, 3) array of 3D keypoint positions
            confidence: (34,) array of confidence values
        """
        if not self.show_skeleton:
            return

        # Update joint positions
        for i in range(min(34, len(keypoints_3d))):
            pos = keypoints_3d[i]
            conf = confidence[i] if i < len(confidence) else 0

            # Convert ZED coordinate system to Viser (Y-up)
            # ZED: X-right, Y-down, Z-forward
            # Viser: X-right, Y-up, Z-back
            viser_pos = (float(pos[0]), float(-pos[1]), float(-pos[2]))

            self.joint_handles[i].position = viser_pos

            # Adjust color based on confidence
            if conf > 0.5:
                self.joint_handles[i].color = (0.2, 0.8, 0.2)  # Green - high confidence
            elif conf > 0.2:
                self.joint_handles[i].color = (0.8, 0.8, 0.2)  # Yellow - medium
            else:
                self.joint_handles[i].color = (0.8, 0.2, 0.2)  # Red - low

        # Update bone midpoints
        for i, (start_idx, end_idx) in enumerate(SKELETON_CONNECTIONS):
            if start_idx < len(keypoints_3d) and end_idx < len(keypoints_3d):
                start_pos = keypoints_3d[start_idx]
                end_pos = keypoints_3d[end_idx]
                mid_pos = (start_pos + end_pos) / 2

                viser_pos = (float(mid_pos[0]), float(-mid_pos[1]), float(-mid_pos[2]))
                self.bone_handles[i].position = viser_pos

    def update_robot(self, qpos: np.ndarray):
        """
        Update robot visualization from retargeted joint positions.

        Args:
            qpos: Robot joint positions (7 + 29 = 36 values)
        """
        if not self.show_robot or self.model is None:
            return

        if len(qpos) < 7:
            return

        # Update MuJoCo data
        n = min(len(qpos), self.model.nq)
        self.data.qpos[:n] = qpos[:n]
        mj.mj_forward(self.model, self.data)

        # Update body positions in Viser
        for body_name, (handle, body_id) in self.body_handles.items():
            pos = self.data.xpos[body_id].copy()
            quat = self.data.xquat[body_id].copy()

            # Offset robot to the side of skeleton
            offset_x = 1.5  # 1.5m to the right

            # Convert MuJoCo (Z-up) to Viser (Y-up)
            viser_pos = (float(pos[0]) + offset_x, float(pos[2]), float(-pos[1]))
            viser_quat = (float(quat[0]), float(quat[1]), float(quat[3]), float(-quat[2]))

            handle.position = viser_pos
            handle.wxyz = viser_quat

    def update_stats(self, body_detected: bool = False):
        """Update frame counter and FPS display."""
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
        self.body_detected.value = "✅ Detected" if body_detected else "❌ Not detected"

    def set_status(self, status: str):
        """Update the status text in GUI."""
        self.status_text.value = status

    def close(self):
        """Close the Viser server."""
        pass


class ZEDCapture:
    """ZED real-time body tracking capture with Viser preview and PKL recording."""

    def __init__(
        self,
        resolution: str = "HD720",
        fps: int = 30,
        tracking_model: str = "HUMAN_BODY_ACCURATE",
        preview_port: int = 8084,
        enable_preview: bool = True,
        show_skeleton: bool = True,
        show_robot: bool = True,
    ):
        """
        Initialize ZED capture.

        Args:
            resolution: Camera resolution (HD720, HD1080, HD2K)
            fps: Capture framerate
            tracking_model: Body tracking model (HUMAN_BODY_FAST, HUMAN_BODY_MEDIUM, HUMAN_BODY_ACCURATE)
            preview_port: HTTP port for Viser preview
            enable_preview: Enable Viser preview visualization
            show_skeleton: Show human skeleton in preview
            show_robot: Show retargeted robot in preview
        """
        if not ZED_SDK_AVAILABLE:
            raise RuntimeError("ZED SDK not installed")

        self.resolution = resolution
        self.fps = fps
        self.tracking_model = tracking_model
        self.preview_port = preview_port
        self.enable_preview = enable_preview

        self.running = False
        self.recording = False
        self.recorded_frames: List[Dict] = []

        # ZED camera and objects
        self.zed: Optional[sl.Camera] = None
        self.bodies = None
        self.runtime_params = None

        # Preview
        self.preview: Optional[ZEDViserPreview] = None
        if enable_preview and VISER_AVAILABLE:
            try:
                self.preview = ZEDViserPreview(
                    port=preview_port,
                    show_robot=show_robot,
                    show_skeleton=show_skeleton,
                )
            except Exception as e:
                print(f"⚠️  Preview disabled: {e}")
                self.preview = None

        print("🎥 ZED Capture initialized")
        print(f"   Resolution: {resolution}")
        print(f"   FPS: {fps}")
        print(f"   Tracking: {tracking_model}")

    def start(self) -> Tuple[bool, str]:
        """
        Initialize and start the ZED camera.

        Returns:
            (success, message) tuple
        """
        print("📷 Initializing ZED camera...")

        # Create camera instance
        self.zed = sl.Camera()

        # Set initialization parameters
        init_params = sl.InitParameters()
        init_params.camera_resolution = getattr(sl.RESOLUTION, self.resolution)
        init_params.camera_fps = self.fps
        init_params.depth_mode = sl.DEPTH_MODE.NEURAL
        init_params.coordinate_units = sl.UNIT.METER
        init_params.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP

        # Open camera
        err = self.zed.open(init_params)
        if err != sl.ERROR_CODE.SUCCESS:
            return False, f"Camera initialization failed: {err}"

        # Enable body tracking
        body_params = sl.BodyTrackingParameters()
        body_params.enable_tracking = True
        body_params.enable_body_fitting = True
        body_params.body_format = sl.BODY_FORMAT.BODY_34
        body_params.detection_model = getattr(sl.BODY_TRACKING_MODEL, self.tracking_model)

        err = self.zed.enable_body_tracking(body_params)
        if err != sl.ERROR_CODE.SUCCESS:
            self.zed.close()
            return False, f"Body tracking initialization failed: {err}"

        # Create runtime objects
        self.runtime_params = sl.RuntimeParameters()
        self.bodies = sl.Bodies()

        self.running = True
        print("✅ ZED camera started")

        if self.preview:
            self.preview.set_status("🔄 Tracking active")

        return True, "Camera initialized successfully"

    def stop(self):
        """Stop the ZED camera."""
        self.running = False
        if self.zed:
            self.zed.disable_body_tracking()
            self.zed.close()
            self.zed = None
        print("⏹️  ZED camera stopped")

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

    def process_frame(self) -> Optional[Dict]:
        """
        Grab and process a single frame.

        Returns:
            Frame data dict if body detected, None otherwise
        """
        if not self.running or self.zed is None:
            return None

        # Grab frame
        err = self.zed.grab(self.runtime_params)
        if err != sl.ERROR_CODE.SUCCESS:
            return None

        # Retrieve bodies
        self.zed.retrieve_bodies(self.bodies)

        # Update preview stats
        body_detected = len(self.bodies.body_list) > 0
        if self.preview:
            self.preview.update_stats(body_detected)

        if not body_detected:
            return None

        # Get first detected body
        body = self.bodies.body_list[0]

        # Extract data
        keypoints_3d = np.array(body.keypoint)  # (34, 3)
        orientations = np.array(body.local_orientation_per_joint)  # (34, 4) - wxyz
        confidence = np.array(body.keypoint_confidence)  # (34,)

        # Update skeleton preview
        if self.preview:
            self.preview.update_skeleton(keypoints_3d, confidence)

        # Retarget to robot
        qpos = self._retarget_to_robot(keypoints_3d, orientations)

        # Update robot preview
        if self.preview:
            self.preview.update_robot(qpos)

        # Create frame data
        frame_data = {
            'timestamp': time.time(),
            'keypoints_3d': keypoints_3d.copy(),
            'orientations': orientations.copy(),
            'confidence': confidence.copy(),
            'qpos': qpos.copy(),
            'tracking_id': body.id,
        }

        # Record if recording
        if self.recording:
            self.recorded_frames.append(frame_data)
            if len(self.recorded_frames) % 60 == 0:
                print(f"   📹 Recorded {len(self.recorded_frames)} frames...")

        return frame_data

    def _retarget_to_robot(self, keypoints_3d: np.ndarray, orientations: np.ndarray) -> np.ndarray:
        """
        Retarget ZED skeleton to G1 robot joint positions.

        Args:
            keypoints_3d: (34, 3) keypoint positions
            orientations: (34, 4) quaternions (wxyz)

        Returns:
            Robot qpos array (36 values: 3 pos + 4 quat + 29 joints)
        """
        # Root position from pelvis
        root_pos = keypoints_3d[ZEDBodyKeypoints.PELVIS].copy()

        # Root orientation from pelvis (identity for now, could use spine direction)
        root_quat = np.array([1.0, 0.0, 0.0, 0.0])  # wxyz

        # Extract joint angles from orientations
        joint_angles = np.zeros(29)

        # Lower body mapping
        joint_angles[0] = quat_to_pitch(orientations[ZEDBodyKeypoints.LEFT_HIP])
        joint_angles[1] = quat_to_roll(orientations[ZEDBodyKeypoints.LEFT_HIP])
        joint_angles[2] = quat_to_yaw(orientations[ZEDBodyKeypoints.LEFT_HIP])
        joint_angles[3] = quat_to_pitch(orientations[ZEDBodyKeypoints.LEFT_KNEE])
        joint_angles[4] = quat_to_pitch(orientations[ZEDBodyKeypoints.LEFT_ANKLE])
        joint_angles[5] = quat_to_roll(orientations[ZEDBodyKeypoints.LEFT_ANKLE])

        joint_angles[6] = quat_to_pitch(orientations[ZEDBodyKeypoints.RIGHT_HIP])
        joint_angles[7] = quat_to_roll(orientations[ZEDBodyKeypoints.RIGHT_HIP])
        joint_angles[8] = quat_to_yaw(orientations[ZEDBodyKeypoints.RIGHT_HIP])
        joint_angles[9] = quat_to_pitch(orientations[ZEDBodyKeypoints.RIGHT_KNEE])
        joint_angles[10] = quat_to_pitch(orientations[ZEDBodyKeypoints.RIGHT_ANKLE])
        joint_angles[11] = quat_to_roll(orientations[ZEDBodyKeypoints.RIGHT_ANKLE])

        # Waist mapping
        joint_angles[12] = quat_to_yaw(orientations[ZEDBodyKeypoints.SPINE_2])
        joint_angles[13] = quat_to_roll(orientations[ZEDBodyKeypoints.SPINE_2])
        joint_angles[14] = quat_to_pitch(orientations[ZEDBodyKeypoints.SPINE_2])

        # Upper body mapping
        joint_angles[15] = quat_to_pitch(orientations[ZEDBodyKeypoints.LEFT_SHOULDER])
        joint_angles[16] = quat_to_roll(orientations[ZEDBodyKeypoints.LEFT_SHOULDER])
        joint_angles[17] = quat_to_yaw(orientations[ZEDBodyKeypoints.LEFT_SHOULDER])
        joint_angles[18] = quat_to_pitch(orientations[ZEDBodyKeypoints.LEFT_ELBOW])
        joint_angles[19] = quat_to_roll(orientations[ZEDBodyKeypoints.LEFT_WRIST])
        joint_angles[20] = quat_to_pitch(orientations[ZEDBodyKeypoints.LEFT_WRIST])
        joint_angles[21] = quat_to_yaw(orientations[ZEDBodyKeypoints.LEFT_WRIST])

        joint_angles[22] = quat_to_pitch(orientations[ZEDBodyKeypoints.RIGHT_SHOULDER])
        joint_angles[23] = quat_to_roll(orientations[ZEDBodyKeypoints.RIGHT_SHOULDER])
        joint_angles[24] = quat_to_yaw(orientations[ZEDBodyKeypoints.RIGHT_SHOULDER])
        joint_angles[25] = quat_to_pitch(orientations[ZEDBodyKeypoints.RIGHT_ELBOW])
        joint_angles[26] = quat_to_roll(orientations[ZEDBodyKeypoints.RIGHT_WRIST])
        joint_angles[27] = quat_to_pitch(orientations[ZEDBodyKeypoints.RIGHT_WRIST])
        joint_angles[28] = quat_to_yaw(orientations[ZEDBodyKeypoints.RIGHT_WRIST])

        # Combine into qpos
        qpos = np.concatenate([root_pos, root_quat, joint_angles])
        return qpos

    def save_recording(self, output_path: str) -> bool:
        """
        Save recorded frames to PKL file.

        Args:
            output_path: Output PKL file path

        Returns:
            True if successful
        """
        if not self.recorded_frames:
            print("❌ No frames to save")
            return False

        num_frames = len(self.recorded_frames)

        # Extract arrays
        root_pos = np.zeros((num_frames, 3))
        root_rot = np.zeros((num_frames, 4))
        dof_pos = np.zeros((num_frames, 29))
        keypoints_3d = np.zeros((num_frames, 34, 3))
        orientations = np.zeros((num_frames, 34, 4))
        confidence = np.zeros((num_frames, 34))

        for i, frame in enumerate(self.recorded_frames):
            qpos = frame['qpos']
            root_pos[i] = qpos[:3]
            root_rot[i] = qpos[3:7]  # wxyz
            dof_pos[i] = qpos[7:36]
            keypoints_3d[i] = frame['keypoints_3d']
            orientations[i] = frame['orientations']
            confidence[i] = frame['confidence']

        # Convert quaternion from wxyz to xyzw for consistency
        root_rot_xyzw = np.column_stack([
            root_rot[:, 1], root_rot[:, 2], root_rot[:, 3], root_rot[:, 0]
        ])

        # Create PKL data
        pkl_data = {
            'fps': self.fps,
            'root_pos': root_pos,
            'root_rot': root_rot_xyzw,
            'dof_pos': dof_pos,
            'skeleton_data': {
                'keypoints_3d': keypoints_3d,
                'orientations': orientations,
                'confidence': confidence,
            },
            'metadata': {
                'capture_date': datetime.now().isoformat(),
                'source': 'zed_realtime',
                'resolution': self.resolution,
                'tracking_model': self.tracking_model,
                'camera_fps': self.fps,
            }
        }

        # Save to file
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'wb') as f:
            pickle.dump(pkl_data, f)

        print(f"💾 Saved recording to: {output_path}")
        print(f"   Frames: {num_frames}")
        print(f"   Duration: {num_frames/self.fps:.2f}s")

        return True


def run_capture(
    output: Optional[str] = None,
    duration: float = 0,
    resolution: str = "HD720",
    fps: int = 30,
    tracking_model: str = "HUMAN_BODY_ACCURATE",
    preview_port: int = 8084,
    preview_only: bool = False,
    no_preview: bool = False,
    show_skeleton: bool = True,
    show_robot: bool = True,
):
    """
    Run ZED capture session.

    Args:
        output: Output PKL path (None for preview-only)
        duration: Recording duration in seconds (0 = until interrupted)
        resolution: Camera resolution
        fps: Capture framerate
        tracking_model: Body tracking model
        preview_port: Viser preview port
        preview_only: Run preview without recording
        no_preview: Disable Viser preview
        show_skeleton: Show human skeleton in preview
        show_robot: Show retargeted robot in preview
    """
    print("=" * 60)
    print("🎥 ZED 2i Real-time Body Tracking")
    print("=" * 60)

    # Initialize capture
    capture = ZEDCapture(
        resolution=resolution,
        fps=fps,
        tracking_model=tracking_model,
        preview_port=preview_port,
        enable_preview=not no_preview,
        show_skeleton=show_skeleton,
        show_robot=show_robot,
    )

    # Setup signal handler
    stop_requested = [False]

    def signal_handler(signum, frame):
        print("\n⏹️  Stop signal received...")
        stop_requested[0] = True

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Start camera
    success, message = capture.start()
    if not success:
        print(f"❌ {message}")
        return 1

    # Start recording if output specified
    if output and not preview_only:
        capture.start_recording()
        print(f"📁 Output: {output}")
        if duration > 0:
            print(f"⏱️  Duration: {duration}s")
        else:
            print("⏱️  Duration: Until stopped (Ctrl+C)")

    print()
    if not no_preview:
        print(f"🌐 Preview: http://localhost:{preview_port}")
    print()
    print("Stand in front of the camera (2-3 meters)")
    print("Press Ctrl+C to stop...")
    print()

    # Main capture loop
    start_time = time.time()
    last_status_time = time.time()

    try:
        while not stop_requested[0]:
            # Process frame
            frame_data = capture.process_frame()

            # Check duration limit
            if duration > 0 and output and not preview_only:
                elapsed = time.time() - start_time
                if elapsed >= duration:
                    print(f"\n⏱️  Duration reached ({duration}s)")
                    break

            # Status update every second
            now = time.time()
            if now - last_status_time >= 1.0:
                if output and not preview_only:
                    recorded = len(capture.recorded_frames)
                    print(f"   📹 Frames: {recorded}")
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
                capture.save_recording(output)
            else:
                print("⚠️  No frames recorded (was a body detected?)")

        capture.stop()

    print()
    print("=" * 60)
    print("✅ Capture session complete")
    print("=" * 60)

    return 0


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="ZED 2i Real-time Body Tracking with Viser Preview",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Preview only (no recording)
  python capture_zed_realtime.py --preview-only

  # Record for 10 seconds
  python capture_zed_realtime.py --output dance --duration 10

  # Record until stopped (Ctrl+C)
  python capture_zed_realtime.py --output my_motion

  # High quality capture
  python capture_zed_realtime.py --output hq_motion --resolution HD1080 --fps 60
        """
    )

    parser.add_argument(
        "--output", "-o",
        help="Output PKL filename (saved to app/datasets/zed/)"
    )
    parser.add_argument(
        "--duration", "-d",
        type=float,
        default=0,
        help="Recording duration in seconds (0 = until stopped)"
    )
    parser.add_argument(
        "--resolution", "-r",
        choices=["HD720", "HD1080", "HD2K"],
        default="HD720",
        help="Camera resolution (default: HD720)"
    )
    parser.add_argument(
        "--fps", "-f",
        type=int,
        choices=[15, 30, 60],
        default=30,
        help="Capture framerate (default: 30)"
    )
    parser.add_argument(
        "--tracking-model",
        choices=["HUMAN_BODY_FAST", "HUMAN_BODY_MEDIUM", "HUMAN_BODY_ACCURATE"],
        default="HUMAN_BODY_ACCURATE",
        help="Body tracking model (default: HUMAN_BODY_ACCURATE)"
    )
    parser.add_argument(
        "--preview-port",
        type=int,
        default=8084,
        help="Viser preview HTTP port (default: 8084)"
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
    parser.add_argument(
        "--no-skeleton",
        action="store_true",
        help="Hide human skeleton in preview"
    )
    parser.add_argument(
        "--no-robot",
        action="store_true",
        help="Hide retargeted robot in preview"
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
        output_path = f"app/datasets/zed/{safe_name}_{timestamp}.pkl"

    # Run capture
    return run_capture(
        output=output_path,
        duration=args.duration,
        resolution=args.resolution,
        fps=args.fps,
        tracking_model=args.tracking_model,
        preview_port=args.preview_port,
        preview_only=args.preview_only,
        no_preview=args.no_preview,
        show_skeleton=not args.no_skeleton,
        show_robot=not args.no_robot,
    )


if __name__ == "__main__":
    sys.exit(main())
