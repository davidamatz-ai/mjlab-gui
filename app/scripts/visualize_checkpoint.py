#!/usr/bin/env python3
"""
===============================================================================
Checkpoint Visualization Script with Auto-Configuration
===============================================================================

DISCLAIMER: This file was AI-generated on October 4, 2025 to provide easy
checkpoint visualization with automatic motion file resolution for tracking tasks.

PURPOSE:
--------
Loads trained RL checkpoints and visualizes the policy in either:
1. Viser web-based 3D viewer (http://localhost:8080)
2. Native MuJoCo desktop viewer

Automatically handles:
- Task configuration loading
- Motion file resolution for tracking checkpoints
- Policy loading and inference setup
- Viewer initialization

KEY FEATURES:
-------------
- Auto-detects motion file from checkpoint's env.yaml (for tracking tasks)
- Falls back to folder name parsing for motion file discovery
- Server-side task validation to prevent checkpoint/task mismatches
- Single environment mode for smooth visualization
- Support for both velocity and tracking tasks

MOTION FILE RESOLUTION (for Tracking Tasks):
---------------------------------------------
1. Reads motion_file path from logs/rsl_rl/<exp>/<run>/params/env.yaml
2. Uses grep to extract path (avoids YAML parsing issues with tuples)
3. Fallback: Parses motion name from folder name if present
4. Sets env_cfg.commands.motion.motion_file automatically

USAGE:
------
Direct command line:
  uv run python visualize_checkpoint.py \\
    logs/rsl_rl/g1_tracking/2025-10-04_02-45-09/model_50.pt \\
    Mjlab-Tracking-Flat-Unitree-G1-Play \\
    viser \\
    cuda:0

From GUI (called by mjlab_gui.py):
  Automatically invoked when user clicks "Start Visualization"

ARGUMENTS:
----------
1. checkpoint_path: Path to .pt checkpoint file
2. task: Gym environment ID (e.g., Mjlab-Velocity-Flat-Unitree-G1-Play)
3. viewer_type: "viser" (web 3D) or "native" (desktop window)
4. device: "cuda:0", "cuda:1", or "cpu"

VIEWER TYPES:
-------------
- viser: Web-based 3D viewer at http://localhost:8080
  - Interactive camera controls
  - Multiple viewing angles
  - Works in browser
  
- native: MuJoCo desktop viewer window
  - Press ESC to close
  - Built-in MuJoCo controls

RELATED FILES:
--------------
- app/gui/mjlab_gui.py: Web GUI that launches this script
- src/mjlab/scripts/train.py: Creates the checkpoints
- app/scripts/train_motion_local.py: Training wrapper
- logs/rsl_rl/: Checkpoint storage location

KNOWN ISSUES:
-------------
- Viser takes 10-15 seconds to fully initialize
- Native viewer may have display issues on some systems
- Tracking tasks require motion file to be accessible

Last Updated: October 4, 2025
===============================================================================
"""

import sys
from pathlib import Path
from dataclasses import asdict

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.third_party.isaaclab.isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from mjlab.viewer import ViserViewer, NativeMujocoViewer

# Import task registrations
import mjlab.tasks.velocity
import mjlab.tasks.tracking

def visualize(
  checkpoint_path: str,
  task: str = "Mjlab-Velocity-Flat-Unitree-G1-Play",
  viewer_type: str = "viser",
  device: str = "cuda:0"
):
  """Visualize a trained checkpoint."""
  
  checkpoint_path = Path(checkpoint_path)
  if not checkpoint_path.exists():
    print(f"❌ Checkpoint not found: {checkpoint_path}")
    return
  
  print(f"✅ Loading checkpoint: {checkpoint_path}")
  print(f"📋 Task: {task}")
  
  # Load configs
  env_cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
  agent_cfg = load_cfg_from_registry(task, "rl_cfg_entry_point")
  
  # For tracking tasks, try to find the motion file
  if "Tracking" in task:
    # First, try to read motion file path from saved env.yaml using grep
    training_folder = checkpoint_path.parent
    env_yaml = training_folder / "params" / "env.yaml"
    
    motion_file_found = False
    if env_yaml.exists():
      try:
        # Use grep to extract motion_file line (avoids YAML parsing issues)
        import subprocess
        result = subprocess.run(
          ["grep", "motion_file:", str(env_yaml)],
          capture_output=True,
          text=True
        )
        if result.returncode == 0:
          # Parse line like: "    motion_file: /path/to/motion.npz"
          for line in result.stdout.strip().split('\n'):
            if 'motion_file:' in line:
              motion_file = line.split('motion_file:')[1].strip()
              if motion_file and Path(motion_file).exists():
                print(f"🎭 Found motion file from training config: {motion_file}")
                env_cfg.commands.motion.motion_file = motion_file
                motion_file_found = True
                break
      except Exception as e:
        print(f"⚠️  Could not extract motion_file: {e}")
    
    # Fallback: try to extract from folder name
    if not motion_file_found:
      folder_parts = training_folder.name.split('_', 3)
      if len(folder_parts) > 3:
        motion_name = folder_parts[3]
        processed_dir = Path.cwd() / "app" / "datasets" / "processed" / motion_name
        motion_npz = processed_dir / "motion.npz"
        
        if motion_npz.exists():
          print(f"🎭 Found motion file from folder name: {motion_npz}")
          env_cfg.commands.motion.motion_file = str(motion_npz)
          motion_file_found = True
    
    if not motion_file_found:
      print(f"⚠️  Motion file not found! Tracking visualization may not work.")
      print(f"    Checked: {env_yaml if env_yaml.exists() else 'env.yaml not found'}")
  
  # Set to single environment for visualization
  env_cfg.scene.num_envs = 1
  
  # Use specified device
  if not torch.cuda.is_available() and device.startswith("cuda"):
    print("⚠️  CUDA not available, using CPU")
    device = "cpu"
  
  print(f"🖥️  Device: {device}")
  
  # Create environment
  print("🏗️  Creating environment...")
  env = gym.make(task, cfg=env_cfg, device=device)
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  
  # Load checkpoint
  print("🧠 Loading policy...")
  runner = OnPolicyRunner(env, asdict(agent_cfg), log_dir=str(checkpoint_path.parent), device=device)
  runner.load(str(checkpoint_path), map_location=device)
  policy = runner.get_inference_policy(device=device)
  
  if viewer_type == "viser":
    print(f"\n🌐 Starting Viser viewer...")
    print(f"   Open http://localhost:8080 in your browser")
    print(f"\nThe robot will respond to random velocity commands that change every 3-8 seconds.")
    print("Press Ctrl+C to stop\n")
    ViserViewer(env, policy, render_all_envs=False).run()
  else:
    print(f"\n🖼️  Starting Native MuJoCo viewer...")
    print("Press ESC to close the window\n")
    NativeMujocoViewer(env, policy, render_all_envs=False).run()
  
  env.close()
  print("\n✅ Visualization ended")

if __name__ == "__main__":
  if len(sys.argv) < 2:
    print("Usage: uv run python visualize_checkpoint.py <checkpoint_path> [task] [viewer] [device]")
    print(f"\nExample:")
    print(f"  uv run python visualize_checkpoint.py logs/rsl_rl/g1_velocity/2025-10-03_22-28-30/model_499.pt")
    print(f"\nWith options:")
    print(f"  uv run python visualize_checkpoint.py model_499.pt Mjlab-Velocity-Flat-Unitree-G1-Play viser cuda:0")
    sys.exit(1)
  
  checkpoint = sys.argv[1]
  task = sys.argv[2] if len(sys.argv) > 2 else "Mjlab-Velocity-Flat-Unitree-G1-Play"
  viewer = sys.argv[3] if len(sys.argv) > 3 else "viser"
  device = sys.argv[4] if len(sys.argv) > 4 else "cuda:0"
  
  visualize(checkpoint, task, viewer, device)
