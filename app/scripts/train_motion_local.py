#!/usr/bin/env python3
"""
===============================================================================
Motion Imitation Training Wrapper with WandB Bypass
===============================================================================

DISCLAIMER: This file was AI-generated on October 4, 2025 to enable local
motion imitation training without WandB dependencies. It does not modify the
core mjlab codebase.

PURPOSE:
--------
Wraps the mjlab train.py script to enable local motion imitation training by:
1. Bypassing WandB artifact download requirement
2. Using local NPZ motion files from app/datasets/processed/
3. Automatically naming checkpoint folders with motion names
4. Preserving full training functionality without cloud dependencies

KEY FEATURES:
-------------
- Monkey-patches wandb.Api.artifact to return local file paths
- Imports and calls train_main() directly for proper integration
- Extracts motion name from NPZ file path for checkpoint folder naming
- Uses --agent.run-name to append motion name to checkpoint directory
- Restores original WandB functionality after training

TECHNICAL DETAILS:
------------------
The core mjlab train.py script expects:
1. A --registry-name argument for tracking tasks (e.g., "myproject/motion:latest")
2. Downloads motion NPZ from WandB artifact registry
3. Saves checkpoints to logs/rsl_rl/<experiment>/<timestamp>/

This wrapper:
1. Patches wandb.Api.artifact() to return a fake artifact
2. The fake artifact's download() method returns parent dir of local NPZ file
3. Sets --agent.run-name to include motion name (e.g., "dance2_subject5_...")
4. This creates folders like: logs/rsl_rl/g1_tracking/<timestamp>_<motion_name>/

CHECKPOINT FOLDER STRUCTURE:
----------------------------
logs/rsl_rl/
  └── g1_tracking/
      └── 2025-10-04_02-45-09_dance2_subject5_2025-10-04_01-17-13/
          ├── model_0.pt
          ├── model_500.pt
          ├── params/
          │   ├── env.yaml  # Contains motion_file path
          │   └── agent.yaml
          └── summaries/
              └── ... (TensorBoard logs)

USAGE:
------
Called by mjlab_gui.py via:
  python train_motion_local.py \\
    --task Mjlab-Tracking-Flat-Unitree-G1 \\
    --motion-file <path/to/motion.npz> \\
    --num-envs 1024 \\
    --max-iterations 30000 \\
    --save-interval 500 \\
    --learning-rate 0.0005 \\
    --device cuda:0

Or import directly:
  from train_motion_local import train_with_local_motion
  train_with_local_motion(...)

ARGUMENTS:
----------
- task: Environment name (e.g., Mjlab-Tracking-Flat-Unitree-G1)
- motion_file: Path to processed NPZ file
- num_envs: Number of parallel environments (512-8192)
- max_iterations: Training iterations (30000 ≈ 4 hours)
- save_interval: Checkpoint save frequency
- learning_rate: PPO learning rate (default: 5e-4)
- device: CUDA device (cuda:0 or cuda:1)

OUTPUT:
-------
- Checkpoints saved to logs/rsl_rl/g1_tracking/<timestamp>_<motion_name>/
- TensorBoard logs for training metrics
- params/ folder with env.yaml and agent.yaml configs

RELATED FILES:
--------------
- src/mjlab/scripts/train.py: Core training script (not modified)
- app/gui/mjlab_gui.py: GUI that calls this wrapper
- app/scripts/visualize_checkpoint.py: Loads checkpoints for visualization

KNOWN ISSUES:
-------------
- Only uses single GPU (cuda:0) - multi-GPU requires core changes
- WandB warnings appear but are harmless
- Training is CPU-bound during policy updates (GPU waits)

Last Updated: October 4, 2025
===============================================================================
"""

import sys
import os
from pathlib import Path


def train_with_local_motion(
    task: str,
    motion_file: str,
    num_envs: int,
    max_iterations: int,
    save_interval: int,
    learning_rate: float,
    device: str = "cuda:0",
    record_video: bool = False,
    video_interval: int = 2000,
    resume: bool = False,
    load_run: str = None,
    load_checkpoint: str = None
):
    """Train motion imitation with local NPZ file by patching WandB."""
    
    # Add src to path so we can import train script
    sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
    
    # Set up environment
    os.environ["MUJOCO_GL"] = "egl"
    
    # Patch wandb BEFORE importing train script
    import wandb
    
    original_artifact = wandb.Api.artifact
    
    def fake_artifact(self, name):
        """Return a fake artifact that points to our local NPZ file."""
        print(f"[LOCAL TRAINING] Intercepting WandB artifact request: {name}")
        print(f"[LOCAL TRAINING] Using local motion file: {motion_file}")
        
        class FakeArtifact:
            def download(self):
                # Return parent directory of our NPZ file
                # train.py expects to find "motion.npz" in the returned directory
                return str(Path(motion_file).parent)
        
        return FakeArtifact()
    
    # Apply the patch
    wandb.Api.artifact = fake_artifact
    
    try:
        # Now import and run the train script directly
        from mjlab.scripts.train import main as train_main
        
        # Extract motion name from file path for folder naming
        motion_name = Path(motion_file).parent.name  # e.g., "dance2_subject5_2025-10-04_01-17-13"
        
        # Build argv for tyro to parse
        sys.argv = [
            "train",
            task,
            "--registry-name", "local/motion",  # Required but will be intercepted
            "--env.scene.num-envs", str(num_envs),
            "--agent.max-iterations", str(max_iterations),
            "--agent.save-interval", str(save_interval),
            "--agent.algorithm.learning-rate", str(learning_rate),
            "--agent.logger", "tensorboard",
            "--agent.run-name", motion_name,  # Add motion name to checkpoint folder
            "--device", device,
        ]

        # Add resume arguments if enabled
        if resume and load_run and load_checkpoint:
            sys.argv.extend([
                "--agent.resume", "True",
                "--agent.load-run", load_run,
                "--agent.load-checkpoint", load_checkpoint
            ])

        # Add video recording if enabled
        if record_video:
            sys.argv.extend([
                "--env.video-interval", str(video_interval)
            ])

        # Run training
        train_main()
        return 0
        
    except Exception as e:
        print(f"❌ Training error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1
        
    finally:
        # Restore original wandb
        wandb.Api.artifact = original_artifact


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--motion-file", required=True)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--max-iterations", type=int, default=30000)
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--video", action="store_true", help="Record training videos")
    parser.add_argument("--video-interval", type=int, default=2000, help="Record video every N iterations")
    parser.add_argument("--resume", default="False", help="Resume from checkpoint")
    parser.add_argument("--load-run", help="Run folder to load from")
    parser.add_argument("--load-checkpoint", help="Checkpoint file to load")

    args = parser.parse_args()

    train_with_local_motion(
        args.task,
        args.motion_file,
        args.num_envs,
        args.max_iterations,
        args.save_interval,
        args.learning_rate,
        args.device,
        args.video,
        args.video_interval,
        args.resume == "True",
        args.load_run,
        args.load_checkpoint
    )

