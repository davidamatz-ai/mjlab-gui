#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sim2Sim implementation using mjlab simulation.
This provides sim2sim functionality without requiring the complex ROS 2 setup.
"""

import argparse
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Sim2Sim testing using mjlab simulation")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint file")
    parser.add_argument("--task", required=True, help="Task type (e.g., Tracking)")
    parser.add_argument("--robot_type", default="g1", help="Robot type (default: g1)")
    parser.add_argument("--start_step", type=int, default=0, help="Start step (default: 0)")
    parser.add_argument("--ext_pos_corr", action="store_true", help="Enable external position correction")
    
    args = parser.parse_args()
    
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"ERROR: Checkpoint not found: {checkpoint_path}")
        sys.exit(1)
    
    print(f"Starting Sim2Sim testing with mjlab simulation")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Task: {args.task}")
    print(f"Robot: {args.robot_type.upper()}")
    print(f"Start Step: {args.start_step}")
    print(f"Ext Pos Corr: {args.ext_pos_corr}")
    
    # Import and run the mjlab simulation
    try:
        # Add the src directory to the Python path
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
        from mjlab.scripts.visualize_checkpoint import main as visualize_main
        
        # Set up arguments for the visualization script
        sys.argv = [
            "visualize_checkpoint.py",
            "--checkpoint", str(checkpoint_path),
            "--task", args.task,
            "--headless", "false"
        ]
        
        print("Launching mjlab simulation...")
        visualize_main()
        
    except ImportError as e:
        print(f"ERROR: Could not import mjlab visualization: {e}")
        print("Make sure you're running from the mjlab project directory")
        sys.exit(1)
    except Exception as e:
        print(f"ERROR: Error running simulation: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
