#!/usr/bin/env python3
"""
Minimal mjlab GUI - Clean version without problematic components
"""

import gradio as gr
from pathlib import Path
import os
import subprocess
import sys

# Add mjlab to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

def format_checkpoint_list():
    """Get list of available checkpoints."""
    checkpoint_dir = Path("logs/rsl_rl")
    if not checkpoint_dir.exists():
        return ["No checkpoints found"]
    
    checkpoints = []
    for subdir in checkpoint_dir.iterdir():
        if subdir.is_dir():
            for file in subdir.glob("model_*.pt"):
                checkpoint_name = f"{subdir.name} | {file.name}"
                checkpoints.append(checkpoint_name)
    
    return checkpoints if checkpoints else ["No checkpoints found"]

def start_sim2sim(checkpoint_path, robot_type, start_step, ext_pos_corr):
    """Start sim2sim testing."""
    try:
        if not checkpoint_path or checkpoint_path == "No checkpoints found":
            return "❌ Please select a valid checkpoint", "No checkpoint selected"
        
        # Get the actual checkpoint path
        checkpoint_dir = Path("logs/rsl_rl")
        for subdir in checkpoint_dir.iterdir():
            if subdir.is_dir() and checkpoint_path.startswith(subdir.name):
                for file in subdir.glob("model_*.pt"):
                    if file.name in checkpoint_path:
                        actual_path = file
                        break
        
        if not actual_path or not actual_path.exists():
            return "❌ Checkpoint not found", f"Checkpoint not found: {actual_path}"
        
        # Check if ONNX file exists
        onnx_dir = actual_path.parent / "onnx_export"
        onnx_file = onnx_dir / "policy.onnx"
        
        if not onnx_file.exists():
            return f"""❌ ONNX file not found: {onnx_file}

Please export the checkpoint to ONNX first:
1. Go to the "🎮 Test & Visualize" tab
2. Select your checkpoint
3. Click "📦 Export to ONNX"
4. Wait for export to complete
5. Then try Sim2Sim again
""", "ONNX file missing"
        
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
        
        # Start the process
        process = subprocess.Popen(full_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        
        status = f"""🔄 Sim2Sim Testing Started

Robot: {robot_type.upper()}
Policy: {actual_path.name}
ONNX: {onnx_file.name}
Start Step: {start_step}
Ext Pos Corr: {ext_pos_corr}

Using motion_tracking_controller with MuJoCo simulation.
MuJoCo simulation should open automatically.
"""
        
        return "🔄 Starting sim2sim testing...", status
        
    except Exception as e:
        return f"❌ Error starting sim2sim: {str(e)}", "Sim2Sim failed"

def main():
    """Create and launch the minimal GUI."""
    
    # Get initial checkpoint list
    initial_checkpoints = format_checkpoint_list()
    initial_value = initial_checkpoints[0] if initial_checkpoints and initial_checkpoints[0] != "No checkpoints found" else None
    
    with gr.Blocks(title="mjlab Training Studio", theme=gr.themes.Soft()) as app:
        gr.Markdown("# 🤖 mjlab Training Studio")
        gr.Markdown("### Minimal Working Version")
        
        with gr.Tab("🔄 Sim2Sim"):
            gr.Markdown("### Sim2Sim Testing")
            gr.Markdown("*Test your trained policies in simulation*")
            
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("#### Configuration")
                    
                    sim2sim_checkpoint = gr.Dropdown(
                        choices=initial_checkpoints,
                        value=initial_value,
                        label="🎯 Select Checkpoint",
                        info="Choose a trained policy to test"
                    )
                    
                    sim2sim_robot_type = gr.Dropdown(
                        choices=["g1", "go1"],
                        value="g1",
                        label="Robot Type",
                        info="Select robot type"
                    )
                    
                    sim2sim_start_step = gr.Number(
                        value=100,
                        label="Start Step",
                        info="Starting step in the motion sequence"
                    )
                    
                    sim2sim_ext_pos_corr = gr.Checkbox(
                        value=False,
                        label="External Position Correction",
                        info="Enable external position correction"
                    )
                    
                    with gr.Row():
                        sim2sim_start_btn = gr.Button("▶️ Start Sim2Sim", variant="primary", size="lg")
                
                with gr.Column(scale=2):
                    gr.Markdown("#### Output")
                    
                    sim2sim_output = gr.Textbox(
                        label="Sim2Sim Log",
                        lines=15,
                        max_lines=25,
                        show_copy_button=True,
                        interactive=False
                    )
        
        # Event handlers
        sim2sim_start_btn.click(
            fn=start_sim2sim,
            inputs=[sim2sim_checkpoint, sim2sim_robot_type, sim2sim_start_step, sim2sim_ext_pos_corr],
            outputs=[gr.Textbox(visible=False), sim2sim_output]
        )
    
    print("=" * 80)
    print("🤖 mjlab Training Studio - Minimal Version")
    print("=" * 80)
    print("\n📁 Working directory:", Path.cwd())
    print("🌐 Web interface starting...")
    print("=" * 80)
    
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )

if __name__ == "__main__":
    main()
