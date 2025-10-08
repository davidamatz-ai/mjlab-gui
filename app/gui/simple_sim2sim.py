#!/usr/bin/env python3
"""
Simple Sim2Sim Launcher - Command Line Interface
Bypasses Gradio issues by providing a simple command-line interface
"""

import sys
import os
import subprocess
from pathlib import Path

# Add mjlab to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

def list_checkpoints():
    """List available checkpoints."""
    checkpoint_dir = Path("logs/rsl_rl")
    if not checkpoint_dir.exists():
        print("❌ No checkpoints found in logs/rsl_rl")
        return []
    
    checkpoints = []
    for subdir in checkpoint_dir.iterdir():
        if subdir.is_dir():
            # Look in subdirectories too (like g1_tracking/2025-10-04_04-21-13_dance2_subject5_2025-10-04_04-07-14/)
            for subsubdir in subdir.iterdir():
                if subsubdir.is_dir():
                    for file in subsubdir.glob("model_*.pt"):
                        checkpoint_name = f"{subdir.name} | {subsubdir.name} | {file.name}"
                        checkpoints.append((checkpoint_name, file))
                else:
                    # Also check files directly in subdir
                    if subsubdir.suffix == ".pt" and "model_" in subsubdir.name:
                        checkpoint_name = f"{subdir.name} | {subsubdir.name}"
                        checkpoints.append((checkpoint_name, subsubdir))
    
    return checkpoints

def start_sim2sim(checkpoint_path, robot_type="g1", start_step=100, ext_pos_corr=False):
    """Start sim2sim testing."""
    try:
        print(f"🔄 Starting Sim2Sim with:")
        print(f"   Checkpoint: {checkpoint_path.name}")
        print(f"   Robot: {robot_type.upper()}")
        print(f"   Start Step: {start_step}")
        print(f"   Ext Pos Corr: {ext_pos_corr}")
        
        # Check if ONNX file exists
        onnx_dir = checkpoint_path.parent / "onnx_export"
        onnx_file = onnx_dir / "policy.onnx"
        
        if not onnx_file.exists():
            print(f"❌ ONNX file not found: {onnx_file}")
            print("Please export the checkpoint to ONNX first using the GUI or:")
            print(f"conda run -n rl-g1 python app/scripts/export_onnx.py --checkpoint {checkpoint_path} --task Mjlab-Tracking-Flat-Unitree-G1-Play")
            return False
        
        # Build ROS launch command
        cmd = [
            "ros2", "launch", "motion_tracking_controller", "mujoco.launch.py",
            f"robot_type:={robot_type}",
            f"policy_path:={onnx_file.absolute()}",
            f"start_step:={int(start_step)}",
            f"ext_pos_corr:={str(ext_pos_corr).lower()}"
        ]
        
        # Set up environment for ROS (clean environment to avoid conda conflicts)
        env = os.environ.copy()
        env.pop('CONDA_DEFAULT_ENV', None)
        env.pop('CONDA_PREFIX', None)
        env.pop('CONDA_PROMPT_MODIFIER', None)
        env.pop('VIRTUAL_ENV', None)
        env['LD_LIBRARY_PATH'] = "/usr/lib/x86_64-linux-gnu:" + env.get('LD_LIBRARY_PATH', '')
        env['PYTHONUNBUFFERED'] = '1'
        
        # Start the process with ROS 2 and workspace sourced
        workspace_path = Path(__file__).parent.parent.parent / "motion_tracking_controller" / "colcon_ws"
        full_cmd = ["bash", "-c", f"source /opt/ros/humble/setup.bash && source {workspace_path}/install/setup.bash && {' '.join(cmd)}"]
        
        print(f"🚀 Launching: {' '.join(cmd)}")
        print("📱 MuJoCo simulation should open automatically...")
        print("🎮 Use joystick for teleop control if needed")
        print("⏹️  Press Ctrl+C to stop")
        
        # Start the process
        process = subprocess.run(full_cmd, env=env)
        
        return True
        
    except KeyboardInterrupt:
        print("\n🛑 Sim2Sim stopped by user")
        return True
    except Exception as e:
        print(f"❌ Error starting sim2sim: {str(e)}")
        return False

def main():
    """Main function."""
    print("=" * 80)
    print("🤖 mjlab Sim2Sim Launcher")
    print("=" * 80)
    
    # List available checkpoints
    checkpoints = list_checkpoints()
    
    if not checkpoints:
        print("❌ No checkpoints found. Please train a policy first.")
        return
    
    print(f"\n📋 Available checkpoints ({len(checkpoints)}):")
    for i, (name, path) in enumerate(checkpoints, 1):
        print(f"  {i}. {name}")
    
    # Get user selection
    try:
        choice = input(f"\n🎯 Select checkpoint (1-{len(checkpoints)}): ").strip()
        if not choice.isdigit() or int(choice) < 1 or int(choice) > len(checkpoints):
            print("❌ Invalid selection")
            return
        
        selected_name, selected_path = checkpoints[int(choice) - 1]
        
        # Get robot type
        robot_type = input("🤖 Robot type (g1/go1) [g1]: ").strip().lower()
        if not robot_type:
            robot_type = "g1"
        if robot_type not in ["g1", "go1"]:
            print("❌ Invalid robot type, using g1")
            robot_type = "g1"
        
        # Get start step
        start_step_input = input("🎬 Start step [100]: ").strip()
        if not start_step_input:
            start_step = 100
        else:
            try:
                start_step = int(start_step_input)
            except ValueError:
                print("❌ Invalid start step, using 100")
                start_step = 100
        
        # Get external position correction
        ext_pos_corr_input = input("🔧 External position correction (y/n) [n]: ").strip().lower()
        ext_pos_corr = ext_pos_corr_input in ["y", "yes", "true", "1"]
        
        # Start sim2sim
        success = start_sim2sim(selected_path, robot_type, start_step, ext_pos_corr)
        
        if success:
            print("✅ Sim2Sim completed successfully")
        else:
            print("❌ Sim2Sim failed")
            
    except KeyboardInterrupt:
        print("\n🛑 Cancelled by user")
    except Exception as e:
        print(f"❌ Error: {str(e)}")

if __name__ == "__main__":
    main()
