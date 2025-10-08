#!/usr/bin/env python3
"""
Ultra Minimal mjlab GUI - Sim2Sim Only
This is a completely fresh, minimal GUI with only Sim2Sim functionality.
"""

import gradio as gr
import subprocess
import os
from pathlib import Path
import sys

# Add mjlab to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

def list_checkpoints():
    """List available checkpoints."""
    checkpoint_dir = Path("logs/rsl_rl")
    if not checkpoint_dir.exists():
        return ["No checkpoints found"]
    
    checkpoints = []
    for subdir in checkpoint_dir.iterdir():
        if subdir.is_dir():
            # Look in subdirectories too
            for subsubdir in subdir.iterdir():
                if subsubdir.is_dir():
                    for file in subsubdir.glob("model_*.pt"):
                        checkpoint_name = f"{subdir.name} | {subsubdir.name} | {file.name}"
                        checkpoints.append(checkpoint_name)
                else:
                    # Also check files directly in subdir
                    if subsubdir.suffix == ".pt" and "model_" in subsubdir.name:
                        checkpoint_name = f"{subdir.name} | {subsubdir.name}"
                        checkpoints.append(checkpoint_name)
    
    return checkpoints if checkpoints else ["No checkpoints found"]

def detect_task_from_checkpoint(checkpoint_path):
    """Detect task from checkpoint path."""
    checkpoint_path = Path(checkpoint_path)
    if "g1_tracking" in str(checkpoint_path):
        return "g1_tracking"
    elif "g1_velocity" in str(checkpoint_path):
        return "g1_velocity"
    else:
        return "g1_tracking"  # default

def start_sim2sim(checkpoint_name, robot_type, start_step, ext_pos_corr):
    """Start sim2sim testing."""
    try:
        if not checkpoint_name or checkpoint_name == "No checkpoints found":
            return "❌ Please select a valid checkpoint", "No checkpoint selected"
        
        # Find the actual checkpoint file
        checkpoint_dir = Path("logs/rsl_rl")
        checkpoint_file = None
        
        for subdir in checkpoint_dir.iterdir():
            if subdir.is_dir():
                for subsubdir in subdir.iterdir():
                    if subsubdir.is_dir():
                        for file in subsubdir.glob("model_*.pt"):
                            checkpoint_name_candidate = f"{subdir.name} | {subsubdir.name} | {file.name}"
                            if checkpoint_name_candidate == checkpoint_name:
                                checkpoint_file = file
                                break
                    else:
                        if subsubdir.suffix == ".pt" and "model_" in subsubdir.name:
                            checkpoint_name_candidate = f"{subdir.name} | {subsubdir.name}"
                            if checkpoint_name_candidate == checkpoint_name:
                                checkpoint_file = subsubdir
                                break
        
        if not checkpoint_file:
            return "❌ Checkpoint file not found", "Checkpoint not found"
        
        # Check if ONNX file exists
        onnx_dir = checkpoint_file.parent / "onnx_export"
        onnx_file = onnx_dir / "policy.onnx"
        
        if not onnx_file.exists():
            return f"""❌ ONNX file not found: {onnx_file}

Please export the checkpoint to ONNX first:
1. Go to the "🎮 Test & Visualize" tab in the main GUI
2. Select your checkpoint
3. Click "📦 Export to ONNX"
4. Wait for export to complete
5. Then try Sim2Sim again

Alternatively, you can export manually:
conda run -n rl-g1 python app/scripts/export_onnx.py --checkpoint {checkpoint_file} --task {detect_task_from_checkpoint(checkpoint_file)}
""", "ONNX file missing"
        
        # Check if ROS 2 is available
        try:
            env = os.environ.copy()
            env.pop('CONDA_DEFAULT_ENV', None)
            env.pop('CONDA_PREFIX', None)
            env.pop('CONDA_PROMPT_MODIFIER', None)
            env.pop('VIRTUAL_ENV', None)
            env['LD_LIBRARY_PATH'] = "/usr/lib/x86_64-linux-gnu:" + env.get('LD_LIBRARY_PATH', '')
            
            result = subprocess.run([
                "bash", "-c", 
                "source /opt/ros/humble/setup.bash && which ros2"
            ], capture_output=True, text=True, env=env)
            
            if result.returncode != 0:
                return "❌ ROS 2 not found. Please install ROS 2 Humble first.", "ROS 2 not installed"
        except Exception:
            return "❌ ROS 2 not found. Please install ROS 2 Humble first.", "ROS 2 not installed"
        
        # Check if motion_tracking_controller package is available
        try:
            env = os.environ.copy()
            env.pop('CONDA_DEFAULT_ENV', None)
            env.pop('CONDA_PREFIX', None)
            env.pop('CONDA_PROMPT_MODIFIER', None)
            env.pop('VIRTUAL_ENV', None)
            env['LD_LIBRARY_PATH'] = "/usr/lib/x86_64-linux-gnu:" + env.get('LD_LIBRARY_PATH', '')
            
            workspace_path = Path(__file__).parent.parent.parent / "motion_tracking_controller" / "colcon_ws"
            result = subprocess.run([
                "bash", "-c", 
                f"source /opt/ros/humble/setup.bash && source {workspace_path}/install/setup.bash && ros2 pkg list | grep motion_tracking_controller"
            ], capture_output=True, text=True, env=env)
            
            if result.returncode != 0 or "motion_tracking_controller" not in result.stdout:
                return """❌ motion_tracking_controller package not built

The motion_tracking_controller package needs to be built first. This requires:
1. Installing legged_control2 framework
2. Building the motion_tracking_controller package

For now, you can test your policies using the command line:
python app/gui/simple_sim2sim.py

To complete the ROS 2 setup, you'll need to install the legged_control2 framework.""", "Package not built"
        except Exception:
            return "❌ Could not check motion_tracking_controller package availability", "Package check failed"
        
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
        
        # Run in background
        process = subprocess.Popen(full_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        
        status = f"""🔄 Sim2Sim Testing Started

Robot: {robot_type.upper()}
Policy: {checkpoint_file.name}
ONNX: {onnx_file.name}
Start Step: {start_step}
Ext Pos Corr: {ext_pos_corr}

Using motion_tracking_controller with MuJoCo simulation.
MuJoCo simulation should open automatically.
Use joystick for teleop control if needed.
"""
        
        return "🔄 Starting sim2sim testing...", status
        
    except Exception as e:
        return f"❌ Error starting sim2sim: {str(e)}", "Sim2Sim failed"

def create_interface():
    """Create the Gradio interface."""
    
    with gr.Blocks(title="mjlab Sim2Sim", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🤖 mjlab Sim2Sim Testing")
        gr.Markdown("Test your trained policies in MuJoCo simulation using motion_tracking_controller.")
        
        with gr.Row():
            with gr.Column(scale=1):
                checkpoint_dropdown = gr.Dropdown(
                    choices=list_checkpoints(),
                    label="📁 Select Checkpoint",
                    value=list_checkpoints()[0] if list_checkpoints() else None
                )
                
                robot_type = gr.Dropdown(
                    choices=["g1", "go1"],
                    value="g1",
                    label="🤖 Robot Type"
                )
                
                start_step = gr.Number(
                    value=0,
                    label="🎬 Start Step",
                    info="Starting frame in the motion sequence"
                )
                
                ext_pos_corr = gr.Checkbox(
                    value=False,
                    label="📍 External Position Correction",
                    info="Enable external position correction"
                )
                
                start_btn = gr.Button("▶️ Start Sim2Sim", variant="primary")
                
            with gr.Column(scale=2):
                status_text = gr.Textbox(
                    label="📊 Status",
                    value="Ready to start Sim2Sim testing",
                    interactive=False
                )
                
                output_text = gr.Textbox(
                    label="📝 Output",
                    value="",
                    interactive=False,
                    lines=10
                )
        
        # Event handlers
        start_btn.click(
            fn=start_sim2sim,
            inputs=[checkpoint_dropdown, robot_type, start_step, ext_pos_corr],
            outputs=[status_text, output_text]
        )
    
    return demo

if __name__ == "__main__":
    print("=" * 80)
    print("🤖 mjlab Sim2Sim Testing - Ultra Minimal Version")
    print("=" * 80)
    print()
    print(f"📁 Working directory: {os.getcwd()}")
    print("🌐 Web interface starting...")
    print("=" * 80)
    
    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )
