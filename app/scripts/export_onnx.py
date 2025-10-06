#!/usr/bin/env python3
"""
===============================================================================
ONNX Policy Export Script
===============================================================================

DISCLAIMER: This file was AI-generated on October 4, 2025 to provide easy
ONNX export functionality for trained policies.

PURPOSE:
--------
Exports trained RL policies to ONNX format for deployment to:
- Real robots
- Edge devices
- Other ML frameworks
- Production environments

Automatically detects task type and uses appropriate exporter.

USAGE:
------
python export_onnx.py <checkpoint_path> <task> [output_dir]

Example:
  python export_onnx.py \\
    logs/rsl_rl/g1_tracking/2025-10-04_02-45-09/model_500.pt \\
    Mjlab-Tracking-Flat-Unitree-G1-Play \\
    exports/

OUTPUT:
-------
- <output_dir>/policy.onnx - Exported policy network
- Includes observation normalization if used during training

Last Updated: October 4, 2025
===============================================================================
"""

import sys
from pathlib import Path
from dataclasses import asdict

import torch
from rsl_rl.runners import OnPolicyRunner

from mjlab.third_party.isaaclab.isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from mjlab.tasks.tracking.rl.exporter import export_motion_policy_as_onnx
from mjlab.tasks.velocity.rl.exporter import export_velocity_policy_as_onnx

def export_checkpoint_to_onnx(checkpoint_path: str, task: str, output_dir: str = None):
    """Export a checkpoint to ONNX format."""
    
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return 1
    
    # Default output directory is same as checkpoint
    if output_dir is None:
        output_dir = str(checkpoint_path.parent / "onnx_export")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"📦 Exporting policy to ONNX...")
    print(f"   Checkpoint: {checkpoint_path}")
    print(f"   Task: {task}")
    print(f"   Output: {output_dir}")
    
    try:
        # Load configs
        env_cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
        agent_cfg = load_cfg_from_registry(task, "rl_cfg_entry_point")

        # For motion tracking tasks, load the motion file from training params
        if "Tracking" in task:
            import re
            params_file = checkpoint_path.parent / "params" / "env.yaml"
            if params_file.exists():
                with open(params_file, 'r') as f:
                    content = f.read()
                    # Extract motion_file path using regex
                    match = re.search(r'motion_file:\s*(.+)', content)
                    if match:
                        motion_file = match.group(1).strip()
                        print(f"[INFO] Loading motion file from training params: {motion_file}")
                        env_cfg.commands.motion.motion_file = motion_file

        # Determine device
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

        # Create a minimal runner just to load the checkpoint
        import gymnasium as gym
        from mjlab.rl import RslRlVecEnvWrapper

        # Create environment with single env for export
        env_cfg.scene.num_envs = 1
        env = gym.make(task, cfg=env_cfg, device=device)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        
        # Create runner and load checkpoint
        runner = OnPolicyRunner(env, asdict(agent_cfg), log_dir=str(checkpoint_path.parent), device=device)
        runner.load(str(checkpoint_path), map_location=device)

        # Get policy and normalizer from the algorithm
        policy = runner.alg.policy
        normalizer = runner.alg.policy.actor_obs_normalizer if runner.alg.policy.actor_obs_normalization else None
        
        # Export based on task type
        if "Tracking" in task:
            print("🎭 Exporting motion imitation policy...")
            export_motion_policy_as_onnx(
                env.unwrapped,
                policy,
                path=str(output_dir),
                normalizer=normalizer,
                filename="policy.onnx",
                verbose=True
            )

            # Attach metadata for deployment
            print("📝 Attaching ONNX metadata...")
            from mjlab.tasks.tracking.rl.exporter import attach_onnx_metadata
            attach_onnx_metadata(
                env.unwrapped,
                run_path=str(checkpoint_path.parent),
                path=str(output_dir),
                filename="policy.onnx"
            )
        else:
            print("🎯 Exporting velocity tracking policy...")
            export_velocity_policy_as_onnx(
                policy,
                path=str(output_dir),
                normalizer=normalizer,
                filename="policy.onnx",
                verbose=True
            )

        env.close()
        
        output_file = output_dir / "policy.onnx"
        file_size = output_file.stat().st_size / 1024  # KB
        
        print(f"\n✅ Export successful!")
        print(f"   File: {output_file}")
        print(f"   Size: {file_size:.1f} KB")
        print(f"\n📋 ONNX Model Info:")
        print(f"   - Input: observations (normalized)")
        print(f"   - Output: actions")
        if "Tracking" in task:
            print(f"   - Additional outputs: joint_pos, joint_vel, body states")
        print(f"\n🚀 Ready for deployment!")
        
        return 0
        
    except Exception as e:
        print(f"\n❌ Export failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python export_onnx.py <checkpoint_path> <task> [output_dir]")
        print("\nExample:")
        print("  python export_onnx.py logs/rsl_rl/g1_tracking/.../model_500.pt Mjlab-Tracking-Flat-Unitree-G1-Play")
        sys.exit(1)
    
    checkpoint = sys.argv[1]
    task = sys.argv[2]
    output_dir = sys.argv[3] if len(sys.argv) > 3 else None
    
    sys.exit(export_checkpoint_to_onnx(checkpoint, task, output_dir))

