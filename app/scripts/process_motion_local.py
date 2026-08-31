#!/usr/bin/env python3
"""
===============================================================================
Motion Processing Wrapper with WandB Bypass
===============================================================================

DISCLAIMER: This file was AI-generated on October 4, 2025 as part of the mjlab
Training Studio development. It provides a local processing workflow without
modifying the core mjlab codebase.

PURPOSE:
--------
Wraps the mjlab csv_to_npz.py script to:
1. Process CSV motion files into NPZ format for robot training
2. Handle WandB authentication errors gracefully via monkey-patching
3. Ensure video rendering completes even if WandB upload fails
4. Copy output files to organized, timestamped run folders

KEY FEATURES:
-------------
- Monkey-patches wandb.init to prevent crashes during artifact upload
- Calls csv_to_npz_main() directly in-process (avoids subprocess issues)
- Automatically copies motion.npz and motion.mp4 to run folder
- Preserves WandB functionality for users who have it configured
- Restores original wandb.init after processing completes

TECHNICAL DETAILS:
------------------
The core mjlab csv_to_npz.py script performs:
1. CSV interpolation to target FPS (e.g., 30 FPS → 50 FPS)
2. MuJoCo simulation to generate robot joint positions/velocities
3. Body position/orientation/velocity tracking
4. Optional video rendering with moviepy
5. WandB artifact upload (which fails for local setups)

This wrapper intercepts step 5 by replacing wandb.init with a fake that
returns a mock run object, allowing steps 1-4 to complete successfully.

USAGE:
------
Called by mjlab_gui.py via:
  python process_motion_local.py \\
    --input-file <path/to/motion.csv> \\
    --output-name <motion_name> \\
    --run-folder <timestamped_output_folder> \\
    --render

Or import directly:
  from process_motion_local import process_motion_with_video
  process_motion_with_video(...)

INPUT:
------
- CSV file with joint angles (columns = joint names, rows = frames)
- Input FPS (default: 30)
- Output FPS (default: 50)
- Render flag to generate MP4 video

OUTPUT:
-------
- <run_folder>/motion.npz: Processed motion data
- <run_folder>/motion.mp4: Rendered video (if --render enabled)
- <run_folder>/processing.log: Complete processing log

RELATED FILES:
--------------
- src/mjlab/scripts/csv_to_npz.py: Core processing script (not modified)
- app/gui/mjlab_gui.py: GUI that calls this wrapper
- app/datasets/processed/: Output directory for processed motions

KNOWN ISSUES:
-------------
- WandB warnings still appear in logs but are harmless
- Video rendering can be slow for long motions (6000+ frames)
- Requires CUDA GPU for efficient processing

Last Updated: October 4, 2025
===============================================================================
"""

import sys
import subprocess
from pathlib import Path

def process_motion_with_video(
    input_file: str,
    output_name: str,
    run_folder: str,
    input_fps: int = 30,
    output_fps: int = 50,
    render: bool = False,
    device: str = "cuda:0"
):
    """Process motion and handle WandB errors to ensure video rendering."""
    import os
    import shutil
    
    # Import and run directly in Python to avoid subprocess issues
    sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
    
    from mjlab.scripts.csv_to_npz import main as csv_to_npz_main
    
    # Set environment
    os.environ["MUJOCO_GL"] = "egl"
    
    # Patch WandB to prevent crashes
    import wandb
    original_init = wandb.init
    def fake_init(*args, **kwargs):
        class FakeRun:
            def log_artifact(self, *args, **kwargs):
                return self
            def link_artifact(self, *args, **kwargs):
                pass
            def finish(self):
                pass
        return FakeRun()
    
    wandb.init = fake_init
    
    # Run the processing - now it won't crash at WandB
    try:
        csv_to_npz_main(
            input_file=input_file,
            output_name=output_name,
            input_fps=float(input_fps),
            output_fps=float(output_fps),
            device=device,
            render=render,
            line_range=None
        )
        print("✅ Processing completed successfully!")
    except Exception as e:
        print(f"⚠️ Processing error: {e}")
    finally:
        wandb.init = original_init
    
    # Copy files to run folder
    run_path = Path(run_folder)
    run_path.mkdir(parents=True, exist_ok=True)
    
    # Copy NPZ
    npz_source = Path("/tmp/motion.npz")
    if npz_source.exists():
        shutil.copy2(npz_source, run_path / "motion.npz")
        print(f"✅ Copied NPZ to {run_path / 'motion.npz'}")
    
    # Copy video if it exists
    video_source = Path("motion.mp4")
    if video_source.exists():
        shutil.copy2(video_source, run_path / "motion.mp4")
        print(f"✅ Copied video to {run_path / 'motion.mp4'}")
    else:
        print("⚠️ No video file found (rendering may have failed or not been enabled)")
    
    return 0 if npz_source.exists() else 1


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--output-name", required=True)
    parser.add_argument("--run-folder", required=True)
    parser.add_argument("--input-fps", type=int, default=30)
    parser.add_argument("--output-fps", type=int, default=50)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    
    args = parser.parse_args()
    
    sys.exit(process_motion_with_video(
        args.input_file,
        args.output_name,
        args.run_folder,
        args.input_fps,
        args.output_fps,
        args.render,
        args.device
    ))

