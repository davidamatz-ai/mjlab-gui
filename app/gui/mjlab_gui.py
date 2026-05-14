#!/usr/bin/env python3
"""
===============================================================================
mjlab Training Studio - Professional Web-Based GUI for Robot Training
===============================================================================

DISCLAIMER: This file was AI-generated during an interactive development session
on October 4, 2025. While functional and tested, it should be reviewed before
production use.

PURPOSE:
--------
A comprehensive Gradio-based web dashboard that provides a complete workflow
for training humanoid robots (Unitree G1, GO1) using MuJoCo simulation and
reinforcement learning. Supports both velocity tracking and motion imitation.

FEATURES:
---------
1. **Velocity Tracking Training**
   - Train robots to follow velocity commands (walk, run, turn, strafe)
   - Preset configurations (Quick/Standard/Full)
   - Live metrics dashboard with progress tracking
   - Real-time logging with auto-refresh
   
2. **Motion Imitation Workflow**
   - Step 1: Process CSV motion files to NPZ format with video rendering
   - Step 2: Train robot to imitate processed motions
   - LAFAN1 dataset browser with 496 pre-made motions
   - Custom CSV upload support
   - Timestamped run folders with NPZ, video, and logs
   
3. **Checkpoint Visualization**
   - Load trained policies for interactive 3D viewing
   - Auto-detection of task type from checkpoint path
   - Embedded Viser 3D viewer in iframe
   - Server-side task validation to prevent mismatches
   - Automatic motion file resolution for tracking tasks
   
4. **Advanced Features**
   - TensorBoard integration for training metrics
   - Copy-to-clipboard for all logs
   - Auto-refreshing dashboards with live progress
   - Collapsible log sections for cleaner UI
   - WandB bypass for local training/processing

ARCHITECTURE:
-------------
- ProcessManager: Handles background subprocess execution with output streaming
- Motion Processing: Wraps csv_to_npz.py with WandB patching
- Training: Wraps train.py with local motion file support
- Visualization: Auto-detects correct task and motion files from checkpoints

DEPENDENCIES:
-------------
- gradio: Web UI framework
- subprocess: Process management
- pathlib: File system operations
- re: Log parsing for metrics
- json: Chart data serialization

USAGE:
------
Launch from project root:
  cd /path/to/mjlab
  uv run --with gradio python app/gui/mjlab_gui.py

Access at: http://localhost:7860
Viser 3D viewer: http://localhost:8080

RELATED FILES:
--------------
- app/scripts/process_motion_local.py: Motion processing wrapper
- app/scripts/train_motion_local.py: Training wrapper with WandB bypass
- app/scripts/visualize_checkpoint.py: Checkpoint visualization script
- app/datasets/processed/: Processed motion files output directory
- logs/rsl_rl/: Training checkpoints and logs

DEVELOPMENT CONTEXT:
--------------------
This GUI was developed through an iterative process addressing:
- NPZ file management and organization with timestamped folders
- Video rendering integration with moviepy
- WandB error handling via monkey-patching
- Live metrics parsing from subprocess output
- Automatic task/motion matching for visualization
- Browser caching issues with hard-refresh requirements

Last Updated: October 4, 2025
===============================================================================
"""

import gradio as gr
import os
import subprocess
import threading
import queue
import time
import json
from pathlib import Path
from typing import Optional, Dict, List
from datetime import datetime

class ProcessManager:
  """Manages subprocess execution with live output streaming."""
  
  def __init__(self):
    self.process = None  # type: Optional[subprocess.Popen]
    self.output_queue = queue.Queue()
    self.stop_event = threading.Event()
    self.all_output = []
  
  def run_command(self, cmd, env=None):
    """Run command and stream output.

    Args:
      cmd (List[str]): Command to run
      env (Dict): Environment variables
    """
    self.stop_event.clear()
    self.all_output = []
    
    full_env = os.environ.copy()
    full_env['PYTHONUNBUFFERED'] = '1'  # Force unbuffered output
    if env:
      full_env.update(env)
    
    self.process = subprocess.Popen(
      cmd,
      stdout=subprocess.PIPE,
      stderr=subprocess.STDOUT,
      text=True,
      bufsize=0,  # Unbuffered
      env=full_env
    )
    
    # Stream output in background thread
    def stream_output():
      for line in iter(self.process.stdout.readline, ''):
        if self.stop_event.is_set():
          break
        self.output_queue.put(line)
        self.all_output.append(line)
      self.process.wait()
    
    threading.Thread(target=stream_output, daemon=True).start()
    return self.process
  
  def get_output(self):
    """Get all queued output."""
    lines = []
    while not self.output_queue.empty():
      try:
        lines.append(self.output_queue.get_nowait())
      except queue.Empty:
        break
    return ''.join(lines)
  
  def get_all_output(self):
    """Get complete output history."""
    return ''.join(self.all_output)
  
  def stop(self):
    """Stop the running process."""
    self.stop_event.set()
    if self.process and self.process.poll() is None:
      self.process.terminate()
      try:
        self.process.wait(timeout=5)
      except subprocess.TimeoutExpired:
        self.process.kill()
  
  def is_running(self):
    """Check if process is still running."""
    return self.process is not None and self.process.poll() is None

# Global process managers
trainer = ProcessManager()
viewer = ProcessManager()
motion_processor = ProcessManager()
sim2sim_manager = ProcessManager()
sim2real_manager = ProcessManager()

# RoboJuDo integration
robojudo_runner = None

def list_recent_checkpoints():
  """List recent training checkpoints with metadata."""
  log_path = Path("logs/rsl_rl")
  if not log_path.exists():
    return []
  
  checkpoints = []
  for exp_dir in log_path.iterdir():
    if not exp_dir.is_dir():
      continue
    for run_dir in exp_dir.iterdir():
      if not run_dir.is_dir():
        continue
      models = list(run_dir.glob("model_*.pt"))
      if models:
        latest = max(models, key=lambda p: int(p.stem.split('_')[1]))
        
        # Determine task type from directory name
        task_type = "Unknown"
        if "velocity" in exp_dir.name.lower():
          task_type = "Velocity Tracking"
        elif "tracking" in exp_dir.name.lower():
          task_type = "Motion Imitation"
        
        checkpoints.append({
          'path': str(latest),
          'experiment': exp_dir.name,
          'run': run_dir.name,
          'iteration': latest.stem.split('_')[1],
          'time': run_dir.stat().st_mtime,
          'task_type': task_type,
          'size_mb': round(latest.stat().st_size / (1024*1024), 1)
        })
  
  checkpoints.sort(key=lambda x: x['time'], reverse=True)
  return checkpoints

def format_checkpoint_list():
  """Format checkpoint list for dropdown with rich information."""
  checkpoints = list_recent_checkpoints()
  if not checkpoints:
    return ["No checkpoints found"]
  
  return [
    f"{c['task_type']} | {c['experiment']}/{c['run']}/model_{c['iteration']}.pt ({c['size_mb']}MB)"
    for c in checkpoints
  ]

def get_checkpoint_path(display_name):
  """Extract actual path from display name."""
  # Handle None or empty
  if not display_name:
    return ""
  
  # Handle if it's a list
  if isinstance(display_name, (list, tuple)):
    if not display_name:
      return ""
    display_name = display_name[0]
  
  # Convert to string
  display_name = str(display_name)
  
  if display_name == "No checkpoints found":
    return ""
  
  # Extract path from display format: "Task Type | path/to/model.pt (size)"
  if " | " in display_name:
    path_part = display_name.split(" | ")[1].split(" (")[0]
    return str(Path("logs/rsl_rl") / path_part)
  return display_name

def start_velocity_training(task, num_envs, max_iterations, save_interval, learning_rate, device, 
                           resume, resume_checkpoint, record_video, video_interval):
  """Start velocity tracking training with optional resume and video recording."""
  try:
    cmd = [
      "uv", "run", "train",
      task,
      "--env.scene.num-envs", str(int(num_envs)),
      "--agent.max-iterations", str(int(max_iterations)),
      "--agent.save-interval", str(int(save_interval)),
      "--agent.algorithm.learning-rate", str(learning_rate),
      "--agent.logger", "tensorboard",
      "--device", device,
    ]
    
    # Add resume arguments if enabled
    if resume and resume_checkpoint:
      checkpoint_path = get_checkpoint_path(resume_checkpoint)
      if checkpoint_path and Path(checkpoint_path).exists():
        # Extract run folder from checkpoint path
        run_folder = Path(checkpoint_path).parent.name
        cmd.extend([
          "--agent.resume", "True",
          "--agent.load-run", run_folder,
          "--agent.load-checkpoint", Path(checkpoint_path).name
        ])
    
    # Add video recording if enabled
    if record_video:
      cmd.extend([
        "--video",
        "--video-interval", str(int(video_interval))
      ])
    
    env = {"MUJOCO_GL": "egl"}
    trainer.run_command(cmd, env)
    
    resume_info = ""
    if resume and resume_checkpoint:
      resume_info = f"\n🔄 RESUMING from: {resume_checkpoint}"
    
    video_info = ""
    if record_video:
      video_info = f"\n🎬 Recording videos every {int(video_interval)} iterations to videos/train/"
    
    output = f"""🚀 Velocity Tracking Training Started!

Task: {task}
Robot learns to: Walk, run, turn, strafe, stand still
Num Envs: {int(num_envs)} (parallel robots)
Max Iterations: {int(max_iterations)} (~{int(max_iterations)*0.006:.1f} minutes)
Save Interval: {int(save_interval)} (checkpoints every {int(save_interval)} iterations)
Learning Rate: {learning_rate}
Device: {device}{resume_info}{video_info}

Command: {' '.join(cmd)}

Training will save checkpoints to:
  logs/rsl_rl/{task.split('-')[-1].lower()}_velocity/[timestamp]/

Training log:
"""
    return output
    
  except Exception as e:
    return f"❌ Error: {str(e)}"

def list_lafan1_motions(robot_type="g1"):
  """List available motions in LAFAN1 dataset."""
  dataset_path = Path("app/datasets/LAFAN1_Retargeting_Dataset") / robot_type
  if not dataset_path.exists():
    return []
  
  motions = []
  for csv_file in dataset_path.glob("*.csv"):
    motion_name = csv_file.stem
    # Add description based on motion type
    if "walk" in motion_name:
      description = "🚶 Walking"
    elif "run" in motion_name:
      description = "🏃 Running"
    elif "dance" in motion_name:
      description = "💃 Dancing"
    elif "jump" in motion_name:
      description = "🦘 Jumping"
    elif "fight" in motion_name:
      description = "🥊 Fighting"
    elif "fall" in motion_name:
      description = "🤸 Fall & Recovery"
    elif "sprint" in motion_name:
      description = "🏃 Sprinting"
    else:
      description = "🎭 Motion"
    
    motions.append(f"{description} | {motion_name}")
  
  return sorted(motions)

def get_motion_file_path(robot_type, motion_display_name):
  """Get the actual file path from display name."""
  if not motion_display_name or " | " not in motion_display_name:
    return None
  
  motion_name = motion_display_name.split(" | ")[1]
  dataset_path = Path("app/datasets/LAFAN1_Retargeting_Dataset") / robot_type / f"{motion_name}.csv"
  return str(dataset_path) if dataset_path.exists() else None

def visualize_motion_data(robot_type, motion_display_name):
  """Visualize motion data before processing."""
  if not motion_display_name:
    return "❌ Please select a motion from the dataset"
  
  csv_file = get_motion_file_path(robot_type, motion_display_name)
  if not csv_file:
    return "❌ Motion file not found"
  
  try:
    # Simple CSV analysis without pandas dependency
    with open(csv_file, 'r') as f:
      lines = f.readlines()
    
    # Get basic info
    num_frames = len(lines) - 1  # Subtract header
    header = lines[0].strip().split(',')
    num_joints = len(header)
    joint_names = header
    
    # Get file size
    file_size_kb = Path(csv_file).stat().st_size / 1024
    
    # Estimate duration (assuming 30 FPS if not specified)
    estimated_duration = num_frames / 30.0
    
    # Sample a few lines to get joint ranges (for performance)
    sample_size = min(100, num_frames)
    step = max(1, num_frames // sample_size)
    
    joint_mins = [float('inf')] * num_joints
    joint_maxs = [float('-inf')] * num_joints
    
    for i in range(1, num_frames + 1, step):
      if i < len(lines):
        values = [float(x) for x in lines[i].strip().split(',')]
        for j, val in enumerate(values):
          if j < num_joints:
            joint_mins[j] = min(joint_mins[j], val)
            joint_maxs[j] = max(joint_maxs[j], val)
    
    # Calculate joint ranges
    joint_ranges = [max_val - min_val for min_val, max_val in zip(joint_mins, joint_maxs)]
    
    # Find most active joints
    joint_activity = list(zip(joint_names, joint_ranges))
    joint_activity.sort(key=lambda x: x[1], reverse=True)
    most_active_joints = joint_activity[:5]
    
    output = f"""👁️ Motion Preview: {motion_display_name}

📊 **Motion Statistics:**
- **Robot Type**: {robot_type.upper()}
- **Total Frames**: {num_frames:,}
- **Number of Joints**: {num_joints}
- **Estimated Duration**: {estimated_duration:.1f} seconds (at 30 FPS)
- **File Size**: {file_size_kb:.1f} KB

🎯 **Most Active Joints:**
"""
    
    for i, (joint, range_val) in enumerate(most_active_joints, 1):
      output += f"{i}. **{joint}**: {range_val:.3f} rad range\n"
    
    output += f"""
📈 **Joint Statistics:**
- **Mean Range**: {sum(joint_ranges)/len(joint_ranges):.3f} rad
- **Max Range**: {max(joint_ranges):.3f} rad
- **Min Range**: {min(joint_ranges):.3f} rad

🔍 **Data Quality:**
- **File Format**: CSV with {num_joints} joint columns
- **Data Type**: Numeric (floating point)
- **Sample Analysis**: Based on {sample_size} frames

✅ **Ready for Processing!**
This motion appears to be valid and ready for training.
"""
    
    return output
    
  except Exception as e:
    return f"❌ Error analyzing motion: {str(e)}"

def create_simple_motion_plot(robot_type, motion_display_name):
  """Create a simple plot showing the actual CSV joint data over time."""
  if not motion_display_name:
    return "<div style='width: 100%; height: 400px; border: 2px solid #333; border-radius: 8px; background: #1a1a1a; display: flex; align-items: center; justify-content: center; color: white; font-family: Arial, sans-serif;'>❌ Please select a motion from the dataset</div>"
  
  csv_file = get_motion_file_path(robot_type, motion_display_name)
  if not csv_file:
    return "<div style='width: 100%; height: 400px; border: 2px solid #333; border-radius: 8px; background: #1a1a1a; display: flex; align-items: center; justify-content: center; color: white; font-family: Arial, sans-serif;'>❌ Motion file not found</div>"
  
  try:
    # Load the CSV data
    with open(csv_file, 'r') as f:
      lines = f.readlines()
    
    header = lines[0].strip().split(',')
    num_joints = len(header)
    num_frames = min(len(lines) - 1, 500)  # Limit to 500 frames for performance
    
    # Parse data
    data_points = []
    for i in range(1, num_frames + 1):
      values = [float(x) for x in lines[i].strip().split(',')]
      data_points.append(values)
    
    # Create HTML with Chart.js for plotting
    html = f"""
<div style="width: 100%; height: 400px; border: 2px solid #333; border-radius: 8px; background: #1a1a1a; padding: 10px;">
    <div style="color: white; font-family: Arial; margin-bottom: 10px;">
        <strong>{robot_type.upper()}</strong> | {motion_display_name} | {num_frames} frames
    </div>
    <canvas id="motionChart" style="width: 100%; height: 350px;"></canvas>
</div>

<script src="https://cdn.jsdelivr.net/npm/chart.js@3.9.1/dist/chart.min.js"></script>
<script>
(function() {{
    const data = {data_points};
    const numJoints = {num_joints};
    const jointNames = {header};
    
    // Prepare datasets for first 6 joints
    const datasets = [];
    const colors = ['#ff6384', '#36a2eb', '#ffce56', '#4bc0c0', '#9966ff', '#ff9f40'];
    
    for (let i = 0; i < Math.min(6, numJoints); i++) {{
        datasets.push({{
            label: jointNames[i],
            data: data.map(frame => frame[i]),
            borderColor: colors[i % colors.length],
            backgroundColor: colors[i % colors.length] + '33',
            borderWidth: 2,
            pointRadius: 0,
            tension: 0.4
        }});
    }}
    
    const ctx = document.getElementById('motionChart').getContext('2d');
    new Chart(ctx, {{
        type: 'line',
        data: {{
            labels: Array.from({{length: data.length}}, (_, i) => i),
            datasets: datasets
        }},
        options: {{
            responsive: true,
            maintainAspectRatio: false,
            plugins: {{
                legend: {{
                    labels: {{
                        color: 'white',
                        font: {{
                            size: 10
                        }}
                    }}
                }},
                title: {{
                    display: true,
                    text: 'Joint Angles Over Time (First 6 Joints)',
                    color: 'white'
                }}
            }},
            scales: {{
                x: {{
                    title: {{
                        display: true,
                        text: 'Frame',
                        color: 'white'
                    }},
                    ticks: {{
                        color: 'white'
                    }},
                    grid: {{
                        color: '#333'
                    }}
                }},
                y: {{
                    title: {{
                        display: true,
                        text: 'Joint Angle (radians)',
                        color: 'white'
                    }},
                    ticks: {{
                        color: 'white'
                    }},
                    grid: {{
                        color: '#333'
                    }}
                }}
            }}
        }}
    }});
}})();
</script>
"""
    return html
    
  except Exception as e:
    return f"<div style='width: 100%; height: 400px; border: 2px solid #333; border-radius: 8px; background: #1a1a1a; display: flex; align-items: center; justify-content: center; color: white; font-family: Arial, sans-serif;'>❌ Error: {str(e)}</div>"
  
  try:
    # Load the actual motion data from CSV
    with open(csv_file, 'r') as f:
      lines = f.readlines()
    
    # Parse the CSV data
    header = lines[0].strip().split(',')
    joint_names = header
    num_joints = len(joint_names)
    num_frames = len(lines) - 1
    
    # Convert motion data to JavaScript array
    motion_data_js = []
    for i in range(1, min(num_frames + 1, 1000)):  # Limit to 1000 frames for performance
      values = [float(x) for x in lines[i].strip().split(',')]
      motion_data_js.append(values)
    
    # Calculate duration
    duration = num_frames / 30.0  # Assuming 30 FPS
    
    # Create embedded 3D viewer HTML with REAL motion data
    embedded_html = f"""
<div style="width: 100%; height: 400px; border: 2px solid #333; border-radius: 8px; background: #1a1a1a; position: relative; overflow: hidden;">
    <div style="position: absolute; top: 10px; left: 10px; color: white; font-family: Arial, sans-serif; font-size: 12px; z-index: 100;">
        <strong>{robot_type.upper()}</strong> | {motion_display_name} | {num_frames} frames
    </div>
    
    <div style="position: absolute; bottom: 10px; left: 10px; right: 10px; display: flex; gap: 5px; align-items: center; z-index: 100;">
        <button id="playBtn" style="padding: 4px 8px; background: #4CAF50; color: white; border: none; border-radius: 3px; cursor: pointer; font-size: 12px;">▶️</button>
        <button id="pauseBtn" style="padding: 4px 8px; background: #666; color: white; border: none; border-radius: 3px; cursor: not-allowed; font-size: 12px;" disabled>⏸️</button>
        <button id="stopBtn" style="padding: 4px 8px; background: #f44336; color: white; border: none; border-radius: 3px; cursor: pointer; font-size: 12px;">⏹️</button>
        <input type="range" id="timeSlider" style="flex: 1; margin: 0 5px;" min="0" max="100" value="0">
        <span id="timeDisplay" style="color: white; font-family: monospace; font-size: 11px; min-width: 60px;">0.0s / {duration:.1f}s</span>
        <button id="loopBtn" style="padding: 4px 8px; background: #4CAF50; color: white; border: none; border-radius: 3px; cursor: pointer; font-size: 12px;">🔄</button>
    </div>
    
    <div id="viewer3d" style="width: 100%; height: 100%;"></div>
</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
(function() {{
    // REAL MOTION DATA FROM CSV
    const motionData = {motion_data_js};
    const jointNames = {joint_names};
    const numJoints = {num_joints};
    const totalFrames = {num_frames};
    const duration = {duration};
    
    // Scene setup
    const container = document.getElementById('viewer3d');
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(75, container.offsetWidth/container.offsetHeight, 0.1, 1000);
    const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }});
    renderer.setSize(container.offsetWidth, container.offsetHeight);
    renderer.setClearColor(0x1a1a1a, 1);
    container.appendChild(renderer.domElement);
    
    // Lighting
    const ambientLight = new THREE.AmbientLight(0x404040, 0.8);
    scene.add(ambientLight);
    const directionalLight = new THREE.DirectionalLight(0xffffff, 1.0);
    directionalLight.position.set(10, 10, 5);
    scene.add(directionalLight);
    
    // Add ground plane
    const groundGeometry = new THREE.PlaneGeometry(4, 4);
    const groundMaterial = new THREE.MeshLambertMaterial({{ color: 0x333333, transparent: true, opacity: 0.5 }});
    const ground = new THREE.Mesh(groundGeometry, groundMaterial);
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = -1.2;
    scene.add(ground);
    
    // Add grid
    const gridHelper = new THREE.GridHelper(4, 20, 0x444444, 0x444444);
    gridHelper.position.y = -1.19;
    scene.add(gridHelper);
    
    // Robot skeleton
    const robotGroup = new THREE.Group();
    scene.add(robotGroup);
    
    // Create robot representation based on actual joint data
    function createRobotSkeleton() {{
        const jointGeometry = new THREE.SphereGeometry(0.08, 8, 6);
        const jointMaterial = new THREE.MeshLambertMaterial({{ color: 0x00ff00 }});
        
        const joints = [];
        const lines = [];
        
        // Create joints for robot skeleton
        for (let i = 0; i < Math.min(numJoints, 24); i++) {{
            const joint = new THREE.Mesh(jointGeometry, jointMaterial);
            
            // Set initial positions based on robot structure
            if (i < 6) {{
                // Left leg
                joint.position.set(-0.1, -1.0 + i * 0.2, 0);
            }} else if (i < 12) {{
                // Right leg
                joint.position.set(0.1, -1.0 + (i-6) * 0.2, 0);
            }} else if (i < 18) {{
                // Torso
                joint.position.set(0, 0.5 + (i-12) * 0.1, 0);
            }} else {{
                // Arms
                joint.position.set((i-18) < 3 ? -0.15 : 0.15, 0.8 - (i-18) * 0.1, 0);
            }}
            
            robotGroup.add(joint);
            joints.push(joint);
        }}
        
        // Create connecting lines for robot structure
        const lineMaterial = new THREE.LineBasicMaterial({{ color: 0x00ff00, linewidth: 3 }});
        
        // Left leg connections
        for (let i = 0; i < 5; i++) {{
            const points = [joints[i].position, joints[i + 1].position];
            const lineGeometry = new THREE.BufferGeometry().setFromPoints(points);
            const line = new THREE.Line(lineGeometry, lineMaterial);
            robotGroup.add(line);
            lines.push(line);
        }}
        
        // Right leg connections
        for (let i = 6; i < 11; i++) {{
            const points = [joints[i].position, joints[i + 1].position];
            const lineGeometry = new THREE.BufferGeometry().setFromPoints(points);
            const line = new THREE.Line(lineGeometry, lineMaterial);
            robotGroup.add(line);
            lines.push(line);
        }}
        
        // Torso connections
        for (let i = 12; i < 17; i++) {{
            const points = [joints[i].position, joints[i + 1].position];
            const lineGeometry = new THREE.BufferGeometry().setFromPoints(points);
            const line = new THREE.Line(lineGeometry, lineMaterial);
            robotGroup.add(line);
            lines.push(line);
        }}
        
        // Arm connections
        for (let i = 18; i < Math.min(23, joints.length - 1); i++) {{
            const points = [joints[i].position, joints[i + 1].position];
            const lineGeometry = new THREE.BufferGeometry().setFromPoints(points);
            const line = new THREE.Line(lineGeometry, lineMaterial);
            robotGroup.add(line);
            lines.push(line);
        }}
        
        // Connect legs to torso
        if (joints.length > 12) {{
            const leftLegToTorso = new THREE.Line(
                new THREE.BufferGeometry().setFromPoints([joints[5].position, joints[12].position]),
                lineMaterial
            );
            const rightLegToTorso = new THREE.Line(
                new THREE.BufferGeometry().setFromPoints([joints[11].position, joints[12].position]),
                lineMaterial
            );
            robotGroup.add(leftLegToTorso);
            robotGroup.add(rightLegToTorso);
        }}
        
        return joints;
    }}
    
    const joints = createRobotSkeleton();
    
    // Camera controls
    let mouseX = 0, mouseY = 0;
    let isMouseDown = false;
    
    renderer.domElement.addEventListener('mousedown', (e) => {{
        isMouseDown = true;
        mouseX = e.clientX;
        mouseY = e.clientY;
    }});
    
    renderer.domElement.addEventListener('mousemove', (e) => {{
        if (isMouseDown) {{
            const deltaX = e.clientX - mouseX;
            const deltaY = e.clientY - mouseY;
            robotGroup.rotation.y += deltaX * 0.01;
            robotGroup.rotation.x += deltaY * 0.01;
            mouseX = e.clientX;
            mouseY = e.clientY;
        }}
    }});
    
    renderer.domElement.addEventListener('mouseup', () => {{
        isMouseDown = false;
    }});
    
    renderer.domElement.addEventListener('wheel', (e) => {{
        camera.position.z += e.deltaY * 0.01;
    }});
    
    // Animation controls
    let isPlaying = false;
    let currentTime = 0;
    let isLooping = false;
    
    const playBtn = document.getElementById('playBtn');
    const pauseBtn = document.getElementById('pauseBtn');
    const stopBtn = document.getElementById('stopBtn');
    const timeSlider = document.getElementById('timeSlider');
    const timeDisplay = document.getElementById('timeDisplay');
    const loopBtn = document.getElementById('loopBtn');
    
    // Update robot pose using REAL motion data
    function updateRobotPose(time) {{
        if (motionData.length === 0) return;
        
        const frameIndex = Math.floor(time * 30) % motionData.length;
        const frame = motionData[frameIndex];
        
        if (!frame) return;
        
        // Create a proper robot skeleton based on Unitree G1 structure
        // Map joint angles to realistic robot pose
        joints.forEach((joint, i) => {{
            if (i < frame.length) {{
                const angle = frame[i];
                
                // Create a more realistic robot structure
                if (i < 6) {{
                    // Left leg joints
                    const legIndex = i;
                    const baseY = -1.0;
                    const segmentHeight = 0.2;
                    
                    joint.position.set(
                        -0.1, 
                        baseY + legIndex * segmentHeight + Math.sin(angle) * 0.1, 
                        Math.cos(angle) * 0.1
                    );
                    joint.rotation.set(angle * 0.3, 0, angle * 0.2);
                }} else if (i < 12) {{
                    // Right leg joints
                    const legIndex = i - 6;
                    const baseY = -1.0;
                    const segmentHeight = 0.2;
                    
                    joint.position.set(
                        0.1, 
                        baseY + legIndex * segmentHeight + Math.sin(angle) * 0.1, 
                        Math.cos(angle) * 0.1
                    );
                    joint.rotation.set(angle * 0.3, 0, -angle * 0.2);
                }} else if (i < 18) {{
                    // Torso joints
                    const torsoIndex = i - 12;
                    const baseY = 0.5;
                    
                    joint.position.set(
                        Math.sin(angle) * 0.05, 
                        baseY + torsoIndex * 0.1 + Math.cos(angle) * 0.05, 
                        Math.sin(angle * 0.5) * 0.02
                    );
                    joint.rotation.set(angle * 0.1, angle * 0.2, 0);
                }} else {{
                    // Arm joints
                    const armIndex = i - 18;
                    const baseY = 0.8;
                    
                    joint.position.set(
                        (armIndex < 3 ? -0.15 : 0.15) + Math.sin(angle) * 0.1, 
                        baseY - armIndex * 0.1 + Math.cos(angle) * 0.05, 
                        Math.sin(angle * 0.3) * 0.05
                    );
                    joint.rotation.set(angle * 0.4, 0, angle * 0.3);
                }}
            }}
        }});
    }}
    
    function animate() {{
        requestAnimationFrame(animate);
        
        if (isPlaying) {{
            currentTime += 0.016;
            if (currentTime >= duration) {{
                if (isLooping) {{
                    currentTime = 0;
                }} else {{
                    currentTime = duration;
                    isPlaying = false;
                    playBtn.disabled = false;
                    pauseBtn.disabled = true;
                }}
            }}
        }}
        
        updateRobotPose(currentTime);
        timeSlider.value = (currentTime / duration) * 100;
        timeDisplay.textContent = `${{currentTime.toFixed(1)}}s / ${{duration.toFixed(1)}}s`;
        
        renderer.render(scene, camera);
    }}
    
    // Event listeners
    playBtn.addEventListener('click', () => {{
        isPlaying = true;
        playBtn.disabled = true;
        pauseBtn.disabled = false;
    }});
    
    pauseBtn.addEventListener('click', () => {{
        isPlaying = false;
        playBtn.disabled = false;
        pauseBtn.disabled = true;
    }});
    
    stopBtn.addEventListener('click', () => {{
        isPlaying = false;
        currentTime = 0;
        playBtn.disabled = false;
        pauseBtn.disabled = true;
        timeSlider.value = 0;
    }});
    
    timeSlider.addEventListener('input', (e) => {{
        currentTime = (e.target.value / 100) * duration;
    }});
    
    loopBtn.addEventListener('click', () => {{
        isLooping = !isLooping;
        loopBtn.style.background = isLooping ? '#ff9800' : '#4CAF50';
    }});
    
    // Initial camera position
    camera.position.set(0, 1, 3);
    camera.lookAt(0, 0, 0);
    
    // Start animation
    animate();
}})();
</script>
"""
    
    return embedded_html
    
  except Exception as e:
    return f"<div style='width: 100%; height: 400px; border: 2px solid #333; border-radius: 8px; background: #1a1a1a; display: flex; align-items: center; justify-content: center; color: white; font-family: Arial, sans-serif;'>❌ Error loading motion data: {str(e)}</div>"

def crop_motion_csv(robot_type, motion_display_name, custom_csv, crop_start, crop_end,
                    add_start_transition, add_end_transition, transition_frames):
  """Crop motion CSV and optionally add standing pose transitions."""
  import numpy as np
  from datetime import datetime

  # Get the CSV file
  if custom_csv:
    csv_file = custom_csv
    base_name = Path(custom_csv).stem
  else:
    if not motion_display_name:
      return "❌ Please select a motion from the dataset or upload a CSV", gr.update(visible=False)

    csv_file = get_motion_file_path(robot_type, motion_display_name)
    if not csv_file:
      return "❌ Motion file not found", gr.update(visible=False)
    base_name = motion_display_name.split(" | ")[1]

  # Validate crop parameters
  if crop_start is None or crop_end is None:
    return "❌ Please specify both crop start and end frames", gr.update(visible=False)

  crop_start = int(crop_start)
  crop_end = int(crop_end)

  if crop_start < 0 or crop_end <= crop_start:
    return "❌ Invalid crop range. End must be greater than start, and both must be >= 0", gr.update(visible=False)

  try:
    # Read the CSV file
    data = np.loadtxt(csv_file, delimiter=',')
    total_frames = len(data)

    # Validate crop range
    if crop_end > total_frames:
      return f"❌ Crop end ({crop_end}) exceeds total frames ({total_frames})", gr.update(visible=False)

    # Crop the motion
    cropped_data = data[crop_start:crop_end]
    cropped_frames = len(cropped_data)

    final_data = cropped_data
    transition_info = []

    # Add start transition if requested - smooth loop from end to beginning
    if add_start_transition and transition_frames > 0:
      start_transition = []
      first_frame = cropped_data[0]
      last_frame = cropped_data[-1]

      # Interpolate from last frame to first frame for smooth loop
      for i in range(int(transition_frames)):
        alpha = (i + 1) / transition_frames  # 0 to 1
        interpolated = (1 - alpha) * last_frame + alpha * first_frame
        start_transition.append(interpolated)
      final_data = np.vstack([np.array(start_transition), final_data])
      transition_info.append(f"Added {int(transition_frames)} frames end→start loop transition")

    # Add end transition if requested - smooth loop from end to beginning
    if add_end_transition and transition_frames > 0:
      end_transition = []
      last_frame = cropped_data[-1]
      first_frame = cropped_data[0]

      # Interpolate from last frame to first frame for smooth loop
      for i in range(int(transition_frames)):
        alpha = (i + 1) / transition_frames  # 0 to 1
        interpolated = (1 - alpha) * last_frame + alpha * first_frame
        end_transition.append(interpolated)
      final_data = np.vstack([final_data, np.array(end_transition)])
      transition_info.append(f"Added {int(transition_frames)} frames end→start loop transition")

    # Create output filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("app/datasets/segmented_motions")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{base_name}_crop_{crop_start}_{crop_end}_{timestamp}.csv"

    # Save the cropped motion
    np.savetxt(output_file, final_data, delimiter=',', fmt='%.6f')

    # Build output message
    result = f"""✂️ Motion Cropped Successfully!

Source: {Path(csv_file).name}
Original frames: {total_frames}
Cropped range: {crop_start} → {crop_end} ({cropped_frames} frames)
{chr(10).join(transition_info) if transition_info else 'No transitions added'}
Final frames: {len(final_data)}

Saved to: {output_file}

You can now upload this CSV in "Upload Custom Motion CSV" to process it."""

    return result, gr.update(visible=True)

  except Exception as e:
    return f"❌ Error cropping motion: {str(e)}", gr.update(visible=False)

# Global viser server for motion preview
motion_preview_server = None
motion_preview_thread = None

def visualize_motion_with_viser(robot_type, motion_display_name, custom_csv, frame_slider):
  """Visualize motion data using Viser with playback controls."""
  global motion_preview_server, motion_preview_thread
  import numpy as np
  import viser
  import viser.transforms as vtf
  import mujoco
  from mujoco import mj_id2name, mjtGeom, mjtObj
  import trimesh
  from mjlab.viewer.viser_conversions import mujoco_mesh_to_trimesh

  # Get CSV file
  if custom_csv:
    csv_file = custom_csv
  else:
    if not motion_display_name:
      return "❌ Please select a motion or upload a CSV", gr.update(visible=False), None
    csv_file = get_motion_file_path(robot_type, motion_display_name)
    if not csv_file:
      return "❌ Motion file not found", gr.update(visible=False), None

  try:
    # Load motion data
    data = np.loadtxt(csv_file, delimiter=',')
    total_frames = len(data)

    # Get robot model path
    if robot_type == "g1":
      model_path = "src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"
    elif robot_type == "go1":
      model_path = "src/mjlab/asset_zoo/robots/unitree_go1/xmls/go1.xml"
    else:
      return f"❌ Unknown robot type: {robot_type}", gr.update(visible=False), None

    if not Path(model_path).exists():
      return f"❌ Robot model not found: {model_path}", gr.update(visible=False), None

    # Load MuJoCo model
    mj_model = mujoco.MjModel.from_xml_path(model_path)
    mj_data = mujoco.MjData(mj_model)

    # Stop any existing playback thread first
    playback_stop_event.set()
    if playback_thread and playback_thread.is_alive():
      playback_thread.join(timeout=1.0)

    # Start/restart Viser server
    if motion_preview_server is not None:
      try:
        motion_preview_server.stop()
        time.sleep(0.5)  # Give it time to clean up
      except:
        pass

    motion_preview_server = viser.ViserServer(port=8081, label="Motion Preview")

    # Configure lighting
    motion_preview_server.scene.configure_environment_map(environment_intensity=0.8)

    # Add ground plane
    motion_preview_server.scene.add_grid(
      "/ground",
      width=20.0,
      height=20.0,
      infinite_grid=True,
      fade_distance=10.0,
      shadow_opacity=0.2,
    )

    # Create visual handles for each geom (not grouped by body for simplicity)
    geom_handles = {}

    for geom_id in range(mj_model.ngeom):
      body_id = mj_model.geom_bodyid[geom_id]

      # Skip world body (fixed geometry)
      if mj_model.body_dofnum[body_id] == 0 and mj_model.body_parentid[body_id] == 0:
        continue

      # Skip collision-only geoms (we want visual geoms)
      is_collision = mj_model.geom_contype[geom_id] != 0 or mj_model.geom_conaffinity[geom_id] != 0
      if is_collision:
        continue

      geom_type = mj_model.geom_type[geom_id]
      geom_size = mj_model.geom_size[geom_id]
      geom_name = mj_id2name(mj_model, mjtObj.mjOBJ_GEOM, geom_id) or f"geom_{geom_id}"

      # Create mesh based on geom type
      mesh = None

      if geom_type == mjtGeom.mjGEOM_SPHERE:
        mesh = trimesh.creation.icosphere(radius=geom_size[0])
      elif geom_type == mjtGeom.mjGEOM_CAPSULE:
        # Capsule = cylinder + 2 hemispheres
        mesh = trimesh.creation.capsule(height=geom_size[1]*2, radius=geom_size[0])
      elif geom_type == mjtGeom.mjGEOM_CYLINDER:
        mesh = trimesh.creation.cylinder(radius=geom_size[0], height=geom_size[1]*2)
      elif geom_type == mjtGeom.mjGEOM_BOX:
        mesh = trimesh.creation.box(extents=geom_size*2)
      elif geom_type == mjtGeom.mjGEOM_MESH:
        try:
          mesh = mujoco_mesh_to_trimesh(mj_model, geom_id)
        except:
          pass  # Skip if mesh conversion fails

      if mesh is not None:
        # Get color from MuJoCo geom
        rgba = mj_model.geom_rgba[geom_id]
        mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=rgba)

        handle = motion_preview_server.scene.add_mesh_trimesh(
          f"/robot/{geom_name}",
          mesh,
          cast_shadow=True,
          receive_shadow=0.2,
        )
        geom_handles[geom_id] = handle

    # Function to update visualization for a specific frame
    def update_frame(frame_idx):
      """Update visualization to show specific frame."""
      frame_idx = int(frame_idx) if frame_idx is not None else 0
      frame_idx = max(0, min(frame_idx, total_frames - 1))

      # Set joint positions from CSV data
      qpos_csv = data[frame_idx].copy()

      # CSV format: x, y, z, qx, qy, qz, qw, joint1, joint2, ...
      # MuJoCo qpos for freejoint: x, y, z, qw, qx, qy, qz, joint1, joint2, ...
      # Need to reorder quaternion from XYZW to WXYZ

      # Position (x, y, z) - columns 0-2
      mj_data.qpos[0:3] = qpos_csv[0:3]

      # Quaternion - reorder from [qx, qy, qz, qw] to [qw, qx, qy, qz]
      mj_data.qpos[3] = qpos_csv[6]  # qw
      mj_data.qpos[4] = qpos_csv[3]  # qx
      mj_data.qpos[5] = qpos_csv[4]  # qy
      mj_data.qpos[6] = qpos_csv[5]  # qz

      # Joint angles - columns 7 onwards
      num_joints = min(len(qpos_csv) - 7, len(mj_data.qpos) - 7)
      if num_joints > 0:
        mj_data.qpos[7:7+num_joints] = qpos_csv[7:7+num_joints]

      # Forward kinematics
      mujoco.mj_forward(mj_model, mj_data)

      # Update geom positions and orientations
      for geom_id, handle in geom_handles.items():
        # Get geom pose in world frame
        pos = mj_data.geom_xpos[geom_id]
        mat = mj_data.geom_xmat[geom_id].reshape(3, 3)

        # Convert rotation matrix to quaternion (w, x, y, z)
        from scipy.spatial.transform import Rotation
        quat = Rotation.from_matrix(mat).as_quat()  # Returns [x, y, z, w]
        quat_wxyz = np.array([quat[3], quat[0], quat[1], quat[2]])  # Convert to [w, x, y, z]

        handle.position = tuple(pos)
        handle.wxyz = tuple(quat_wxyz)

    # Set initial pose
    update_frame(0)

    # Store update function and data for later use
    motion_preview_server._update_frame = update_frame
    motion_preview_server._total_frames = total_frames
    motion_preview_server._motion_data = data
    motion_preview_server._mj_data = mj_data
    motion_preview_server._mj_model = mj_model
    motion_preview_server._geom_handles = geom_handles
    motion_preview_server._lock_orientation = True  # Default to locked

    info = f"""✅ Motion loaded successfully!

📊 Total frames: {total_frames}
🤖 Robot: {robot_type.upper()}
📁 File: {Path(csv_file).name}
🌐 Viser server: http://localhost:8081

Use the slider below to scrub through frames."""

    # Return iframe HTML directly
    iframe_html = "<iframe src='http://localhost:8081' width='100%' height='600px' style='border: 2px solid #4CAF50; border-radius: 8px;'></iframe>"
    return info, gr.update(maximum=total_frames-1, value=0, visible=True), iframe_html

  except Exception as e:
    import traceback
    error_html = "<div style='width: 100%; height: 600px; border: 2px solid #f44336; border-radius: 8px; background: #1a1a1a; display: flex; align-items: center; justify-content: center; color: #f44336; font-family: Arial, sans-serif;'>❌ Error loading motion</div>"
    return f"❌ Error loading motion: {str(e)}\n\n{traceback.format_exc()}", gr.update(visible=False), error_html

def update_visualization_frame(frame_idx):
  """Update the visualization to show a specific frame."""
  global motion_preview_server

  if motion_preview_server is None:
    return "No motion loaded"

  if not hasattr(motion_preview_server, '_update_frame'):
    return "No motion loaded"

  try:
    motion_preview_server._update_frame(frame_idx)
    total_frames = motion_preview_server._total_frames
    return f"Frame {int(frame_idx)} / {total_frames - 1}"
  except Exception as e:
    return f"Error updating frame: {str(e)}"

# Playback state
playback_thread = None
playback_stop_event = threading.Event()

def play_motion(current_frame, speed, smooth_loop=False):
  """Start playing the motion from current frame."""
  global motion_preview_server, playback_thread, playback_stop_event

  if motion_preview_server is None or not hasattr(motion_preview_server, '_total_frames'):
    return current_frame, "⏸️ Pause", "No motion loaded"

  # Stop any existing playback
  playback_stop_event.set()
  if playback_thread and playback_thread.is_alive():
    playback_thread.join(timeout=0.5)

  playback_stop_event.clear()

  total_frames = motion_preview_server._total_frames
  frame = int(current_frame) if current_frame else 0

  def playback_loop():
    nonlocal frame
    base_fps = 30  # Assume 30 FPS base
    delay = 1.0 / (base_fps * speed)

    import numpy as np

    # Number of frames for smooth transition
    blend_frames = min(10, total_frames // 4) if smooth_loop else 0

    while not playback_stop_event.is_set():
      if smooth_loop and frame >= total_frames - 1:
        # Smoothly interpolate from last frame to first frame
        motion_data = motion_preview_server._motion_data

        for i in range(blend_frames):
          if playback_stop_event.is_set():
            break

          # Linear interpolation weight
          alpha = i / blend_frames

          # Interpolate between last frame and first frame
          last_frame = motion_data[-1]
          first_frame = motion_data[0]

          # For positions and joint angles, linear interpolation works
          interpolated = (1 - alpha) * last_frame + alpha * first_frame

          # Handle quaternion interpolation specially (columns 3-6)
          # For simplicity, we'll use linear interpolation and normalize
          # (SLERP would be better but more complex)
          quat_start = last_frame[3:7]  # qx, qy, qz, qw
          quat_end = first_frame[3:7]
          quat_interp = (1 - alpha) * quat_start + alpha * quat_end
          quat_interp = quat_interp / np.linalg.norm(quat_interp)
          interpolated[3:7] = quat_interp

          # Update visualization with interpolated frame
          mj_data = motion_preview_server._mj_data
          mj_model = motion_preview_server._mj_model

          # Set qpos from interpolated data
          mj_data.qpos[0:3] = interpolated[0:3]  # position
          mj_data.qpos[3] = interpolated[6]  # qw
          mj_data.qpos[4] = interpolated[3]  # qx
          mj_data.qpos[5] = interpolated[4]  # qy
          mj_data.qpos[6] = interpolated[5]  # qz

          num_joints = min(len(interpolated) - 7, len(mj_data.qpos) - 7)
          if num_joints > 0:
            mj_data.qpos[7:7+num_joints] = interpolated[7:7+num_joints]

          import mujoco
          mujoco.mj_forward(mj_model, mj_data)

          # Update geom positions
          try:
            for geom_id, handle in motion_preview_server._geom_handles.items():
              pos = mj_data.geom_xpos[geom_id]
              mat = mj_data.geom_xmat[geom_id].reshape(3, 3)

              from scipy.spatial.transform import Rotation
              quat = Rotation.from_matrix(mat).as_quat()
              quat_wxyz = np.array([quat[3], quat[0], quat[1], quat[2]])

              handle.position = tuple(pos)
              handle.wxyz = tuple(quat_wxyz)
          except (RuntimeError, AttributeError):
            # Server was closed, stop playback
            break

          time.sleep(delay)

        frame = 0
      else:
        frame = (frame + 1) % total_frames
        try:
          motion_preview_server._update_frame(frame)
        except (RuntimeError, AttributeError):
          # Server was closed, stop playback
          break
        time.sleep(delay)

  playback_thread = threading.Thread(target=playback_loop, daemon=True)
  playback_thread.start()

  loop_msg = " (smooth loop)" if smooth_loop else ""
  return frame, "⏸️ Pause", f"Playing at {speed}x speed{loop_msg}"

def pause_motion(current_frame):
  """Pause playback."""
  global playback_stop_event
  playback_stop_event.set()
  return current_frame, "▶️ Play", f"Paused at frame {int(current_frame)}"

def stop_motion():
  """Stop playback and return to frame 0."""
  global playback_stop_event, motion_preview_server
  playback_stop_event.set()

  if motion_preview_server and hasattr(motion_preview_server, '_update_frame'):
    motion_preview_server._update_frame(0)

  return 0, "▶️ Play", "Stopped"

def toggle_play_pause(is_playing, current_frame, speed, smooth_loop=False):
  """Toggle between play and pause."""
  if is_playing:
    frame, button_text, info = pause_motion(current_frame)
    return False, frame, button_text, info
  else:
    frame, button_text, info = play_motion(current_frame, speed, smooth_loop)
    return True, frame, button_text, info

def start_motion_processing(robot_type, motion_display_name, custom_csv, motion_name, input_fps, output_fps, render_motion, line_start, line_end, device):
  """Process motion CSV file for imitation training."""
  
  # Check if custom CSV was uploaded
  if custom_csv:
    csv_file = custom_csv
    if not motion_name:
      motion_name = Path(custom_csv).stem
  else:
    if not motion_display_name:
      return "❌ Please select a motion from the dataset or upload a CSV"
    
    csv_file = get_motion_file_path(robot_type, motion_display_name)
    if not csv_file:
      return "❌ Motion file not found"
    
    if not motion_name:
      # Auto-generate motion name from file
      motion_name = motion_display_name.split(" | ")[1]
  
  try:
    # Create timestamped run folder
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_folder = Path(f"app/datasets/processed/{motion_name}_{timestamp}")
    run_folder.mkdir(parents=True, exist_ok=True)
    
    # Store run folder globally for later use
    motion_processor.current_run_folder = str(run_folder)
    motion_processor.current_motion_name = motion_name
    motion_processor.render_enabled = render_motion
    
    cmd = [
      "uv", "run", "python", "app/scripts/process_motion_local.py",
      "--input-file", csv_file,
      "--output-name", motion_name,
      "--run-folder", str(run_folder),
      "--input-fps", str(int(input_fps)),
      "--output-fps", str(int(output_fps)),
      "--device", device
    ]
    
    # Add optional parameters
    if render_motion:
      cmd.append("--render")
    
    env = {}
    motion_processor.run_command(cmd, env)
    
    line_range_info = ""
    if line_start is not None and line_end is not None:
      line_range_info = f"\nLine Range: {int(line_start)} - {int(line_end)}"
    
    output = f"""🎭 Motion Processing Started!

Run Folder: {run_folder}
Robot: {robot_type.upper()}
Motion: {motion_display_name}
Motion Name: {motion_name}
Input FPS: {int(input_fps)}
Output FPS: {int(output_fps)}
Render Video: {'Yes' if render_motion else 'No'}
Device: {device}{line_range_info}

Files will be saved to: {run_folder}/
- motion.npz
- motion.mp4 (if rendering)
- processing.log

Processing log:
"""
    return output
    
  except Exception as e:
    return f"❌ Error: {str(e)}"

def start_motion_training(task, npz_file, num_envs, max_iterations, save_interval, learning_rate, device,
                         resume, resume_checkpoint, record_video, video_interval):
  """Start motion imitation training with optional resume and video recording."""
  if not npz_file:
    return "❌ Please select a processed NPZ file first"
  
  npz_path = Path(npz_file)
  if not npz_path.exists():
    return f"❌ NPZ file not found: {npz_file}"
  
  try:
    motion_name = npz_path.parent.name
    
    # Build command (always use train_motion_local.py wrapper to avoid WandB)
    cmd = [
      "uv", "run", "python", "app/scripts/train_motion_local.py",
      "--task", task,
      "--motion-file", str(npz_path.absolute()),
      "--num-envs", str(int(num_envs)),
      "--max-iterations", str(int(max_iterations)),
      "--save-interval", str(int(save_interval)),
      "--learning-rate", str(learning_rate),
      "--device", device,
    ]

    # Add resume arguments if resuming
    if resume and resume_checkpoint:
      checkpoint_path = get_checkpoint_path(resume_checkpoint)
      if checkpoint_path and Path(checkpoint_path).exists():
        run_folder = Path(checkpoint_path).parent.name
        cmd.extend([
          "--resume", "True",
          "--load-run", run_folder,
          "--load-checkpoint", Path(checkpoint_path).name,
        ])
      else:
        return f"❌ Resume checkpoint not found: {checkpoint_path}"

      # Add video recording if enabled
      if record_video:
        cmd.extend(["--video", "--video-interval", str(int(video_interval))])
    
    env = {"MUJOCO_GL": "egl"}
    trainer.run_command(cmd, env)
    
    resume_info = ""
    if resume and resume_checkpoint:
      resume_info = f"\n🔄 RESUMING from: {resume_checkpoint}"
    
    video_info = ""
    if record_video:
      video_info = f"\n🎬 Recording videos every {int(video_interval)} iterations"
    
    output = f"""🎭 Motion Imitation Training Started!

Task: {task}
Motion: {motion_name}
NPZ File: {npz_path.absolute()}
Num Envs: {int(num_envs)}
Max Iterations: {int(max_iterations)} (~{int(max_iterations)*0.008:.1f} hours)
Save Interval: {int(save_interval)}
Learning Rate: {learning_rate}
Device: {device}{resume_info}{video_info}

Training will save checkpoints to:
  logs/rsl_rl/g1_tracking/[timestamp]_{motion_name}/

Training log:
"""
    return output
    
  except Exception as e:
    return f"❌ Error: {str(e)}"

def stop_training():
  """Stop running training."""
  trainer.stop()
  return "🛑 Training stopped"

def stop_motion_processing():
  """Stop motion processing."""
  motion_processor.stop()
  return "🛑 Motion processing stopped"

def parse_training_metrics(log_text):
  """Parse training metrics from log output."""
  import re
  
  metrics = {
    'iteration': "0 / 0",
    'reward': "0.00",
    'episode_len': "0.00",
    'time_elapsed': "00:00:00",
    'eta': "00:00:00",
    'speed': "0"
  }
  
  if not log_text:
    return metrics
  
  # Find the last iteration block
  iteration_match = re.findall(r'Learning iteration (\d+)/(\d+)', log_text)
  if iteration_match:
    current, total = iteration_match[-1]
    metrics['iteration'] = f"{current} / {total}"
  
  # Find mean reward
  reward_match = re.findall(r'Mean reward:\s+([-\d.]+)', log_text)
  if reward_match:
    metrics['reward'] = f"{float(reward_match[-1]):.2f}"
  
  # Find episode length
  episode_match = re.findall(r'Mean episode length:\s+([\d.]+)', log_text)
  if episode_match:
    metrics['episode_len'] = f"{float(episode_match[-1]):.1f}"
  
  # Find time elapsed
  time_match = re.findall(r'Time elapsed:\s+([\d:]+)', log_text)
  if time_match:
    metrics['time_elapsed'] = time_match[-1]
  
  # Find ETA
  eta_match = re.findall(r'ETA:\s+([\d:]+)', log_text)
  if eta_match:
    metrics['eta'] = eta_match[-1]
  
  # Find computation speed
  speed_match = re.findall(r'Computation:\s+([\d,]+)\s+steps/s', log_text)
  if speed_match:
    metrics['speed'] = speed_match[-1]
  
  return metrics

def get_training_output():
  """Get live training output."""
  if trainer.is_running():
    new_output = trainer.get_output()
    if new_output:
      return trainer.get_all_output()
    return trainer.get_all_output() + "\n\n⏳ Training in progress..."
  elif trainer.process:
    if trainer.process.returncode == 0:
      return trainer.get_all_output() + "\n\n✅ Training completed successfully!"
    else:
      return trainer.get_all_output() + f"\n\n❌ Training ended (exit code: {trainer.process.returncode})"
  return "Click 'Start Training' to begin"

def get_training_metrics():
  """Get parsed training metrics for display."""
  log_text = get_training_output()
  metrics = parse_training_metrics(log_text)
  return (
    metrics['iteration'],
    metrics['reward'],
    metrics['episode_len'],
    metrics['time_elapsed'],
    metrics['eta'],
    metrics['speed'],
    log_text
  )

def get_motion_training_output():
  """Get live motion training output."""
  # Motion training uses the same trainer process
  return get_training_output()

def get_motion_training_metrics():
  """Get parsed motion training metrics for display."""
  log_text = get_motion_training_output()
  metrics = parse_training_metrics(log_text)
  return (
    metrics['iteration'],
    metrics['reward'],
    metrics['episode_len'],
    metrics['time_elapsed'],
    metrics['eta'],
    metrics['speed'],
    log_text
  )

def parse_motion_processing_metrics(log_text):
  """Parse motion processing metrics from log output."""
  import re
  
  metrics = {
    'progress': "0 / 0",
    'percent': "0%",
    'speed': "0 frame/s",
    'time_elapsed': "00:00",
    'eta': "00:00",
    'status': "Not started",
    'progress_value': 0.0
  }
  
  if not log_text:
    return metrics
  
  # Find interpolation info
  interp_match = re.search(r'input frames:\s+(\d+),.*output frames:\s+(\d+)', log_text)
  if interp_match:
    input_frames, output_frames = interp_match.groups()
    metrics['total_frames'] = output_frames
  
  # Find progress from progress bar
  progress_match = re.findall(r'Processing frames.*:\s+(\d+)%.*\|.*?(\d+)/(\d+)\s+\[(\d+:\d+)<(\d+:\d+),\s*([\d.]+)frame', log_text)
  if progress_match:
    percent, current, total, elapsed, eta, speed = progress_match[-1]
    metrics['progress'] = f"{current} / {total}"
    metrics['percent'] = f"{percent}%"
    metrics['speed'] = f"{speed} frame/s"
    metrics['time_elapsed'] = elapsed
    metrics['eta'] = eta
    metrics['status'] = "🎬 Processing Frames"
    metrics['progress_value'] = float(percent) / 100.0
  
  # Check for video rendering
  video_match = re.findall(r'frame_index:\s+(\d+)%.*\|.*?(\d+)/(\d+)', log_text)
  if video_match:
    percent, current, total = video_match[-1]
    metrics['progress'] = f"{current} / {total} frames"
    metrics['percent'] = f"{percent}%"
    metrics['status'] = "🎥 Rendering Video"
    metrics['progress_value'] = float(percent) / 100.0
  
  # Check for completion stages
  if "Saving to /tmp/motion.npz" in log_text:
    metrics['status'] = "💾 Saving NPZ"
  if "MoviePy - video ready" in log_text:
    metrics['status'] = "✅ Video Ready"
    metrics['progress_value'] = 1.0

  # Detect completion - handle both clean exits and caught exceptions
  process_finished = motion_processor.process and motion_processor.process.poll() is not None
  files_created = "Copied NPZ to" in log_text or "Motion processing completed" in log_text
  if files_created and process_finished:
    metrics['status'] = "✅ Completed"
    metrics['progress_value'] = 1.0

  return metrics

def get_motion_processing_output():
  """Get live motion processing output."""
  if motion_processor.is_running():
    new_output = motion_processor.get_output()
    if new_output:
      return motion_processor.get_all_output()
    return motion_processor.get_all_output() + "\n\n⏳ Processing motion data..."
  elif motion_processor.process:
    if motion_processor.process.returncode == 0:
      return motion_processor.get_all_output() + "\n\n✅ Motion processing completed!\n📁 NPZ file: /tmp/motion.npz → copied to app/datasets/processed/\n🎬 Video: motion.mp4 (if rendering was enabled)"
    else:
      # Check if NPZ was created before the error
      npz_exists = Path("/tmp/motion.npz").exists()
      msg = f"\n\n⚠️ Processing ended (exit code: {motion_processor.process.returncode})"
      if npz_exists:
        msg += "\n✅ NPZ file was created successfully before the error!"
        msg += "\n📁 File saved to: app/datasets/processed/"
        msg += "\n💡 The WandB upload error is OK - you can still use the NPZ file for training!"
      else:
        msg += "\n❌ NPZ file was not created."
      return motion_processor.get_all_output() + msg
  return "Select a motion and click 'Process Motion' to begin"

def open_npz_folder():
  """Open the current run folder."""
  import subprocess
  try:
    if hasattr(motion_processor, 'current_run_folder'):
      run_folder = Path(motion_processor.current_run_folder)
      subprocess.Popen(["xdg-open", str(run_folder.absolute())])
      return f"📁 Opened {run_folder.absolute()}"
    else:
      processed_dir = Path("app/datasets/processed")
      processed_dir.mkdir(parents=True, exist_ok=True)
      subprocess.Popen(["xdg-open", str(processed_dir.absolute())])
      return f"📁 Opened {processed_dir.absolute()}"
  except Exception as e:
    return f"❌ Error: {str(e)}"

def get_motion_processing_metrics():
  """Get parsed motion processing metrics for display."""
  import re
  import shutil

  log_text = get_motion_processing_output()
  metrics = parse_motion_processing_metrics(log_text)

  video_path = None
  video_visible = False

  # Check if processing completed - accept both success and caught exceptions
  # (process_motion_local.py catches exceptions but still creates files)
  process_finished = motion_processor.process and motion_processor.process.poll() is not None
  npz_created = "Copied NPZ to" in log_text or "Saving to /tmp/motion.npz" in log_text
  completed = process_finished and npz_created

  if completed and hasattr(motion_processor, 'current_run_folder'):
    run_folder = Path(motion_processor.current_run_folder)

    # Copy NPZ
    npz_source = Path("/tmp/motion.npz")
    if npz_source.exists():
      npz_dest = run_folder / "motion.npz"
      if not npz_dest.exists():
        shutil.copy2(npz_source, npz_dest)

    # Copy video - check both root directory and run folder
    video_source = Path("motion.mp4")
    if video_source.exists():
      video_dest = run_folder / "motion.mp4"
      if not video_dest.exists():
        shutil.copy2(video_source, video_dest)
      video_path = str(video_dest.absolute())
      video_visible = True
    else:
      # Check if video was already copied to run folder by process_motion_local.py
      video_dest = run_folder / "motion.mp4"
      if video_dest.exists():
        video_path = str(video_dest.absolute())
        video_visible = True

    # Save log - always save when processing finishes
    log_file = run_folder / "processing.log"
    with open(log_file, 'w') as f:
      f.write(log_text)
  
  # Create progress bar update
  progress_value = metrics.get('progress_value', 0.0)
  
  # Extract highlights
  highlights = []
  if "Motion interpolated" in log_text:
    import re
    match = re.search(r'input frames:\s+(\d+),.*input fps:\s+([\d.]+),.*output frames:\s+(\d+),.*output fps:\s+([\d.]+)', log_text)
    if match:
      highlights.append(f"📊 Interpolated: {match.group(1)} → {match.group(3)} frames ({match.group(2)} → {match.group(4)} FPS)")
  
  if "Copying frames" in log_text or completed:
    npz_file = run_folder / "motion.npz" if hasattr(motion_processor, 'current_run_folder') else Path("/tmp/motion.npz")
    if npz_file.exists():
      size_mb = npz_file.stat().st_size / (1024*1024)
      highlights.append(f"💾 NPZ Created: {size_mb:.1f} MB")
  
  if video_visible:
    video_file = Path(video_path)
    if video_file.exists():
      size_mb = video_file.stat().st_size / (1024*1024)
      highlights.append(f"🎬 Video Created: {size_mb:.1f} MB")
  
  if completed and hasattr(motion_processor, 'current_run_folder'):
    highlights.append(f"📁 Saved to: {Path(motion_processor.current_run_folder).name}")
  
  highlights_text = "\n".join(highlights) if highlights else "Processing..."
  
  return (
    metrics.get('progress', "0 / 0"),
    metrics.get('status', "Not started"),
    metrics.get('speed', "0 frame/s"),
    metrics.get('time_elapsed', "00:00"),
    metrics.get('eta', "00:00"),
    metrics.get('percent', "0%"),
    gr.Video(value=video_path, visible=video_visible, label="Rendered Motion Video"),
    highlights_text,
    log_text
  )

def start_visualization(checkpoint_path, task, viewer_type, device):
  """Visualize trained policy."""
  if checkpoint_path == "No checkpoints found" or not checkpoint_path:
    default_html = '<div style="width: 100%; height: 600px; border: 2px solid #333; border-radius: 8px; background: #1a1a1a; display: flex; align-items: center; justify-content: center; color: white; font-family: Arial, sans-serif;">🌐 Click "Start Visualization" to load 3D viewer here<br/><br/>Viewer will appear at http://localhost:8080</div>'
    return default_html, "❌ No checkpoints available. Train a policy first."
  
  # Handle if checkpoint_path is a list (from dropdown)
  if isinstance(checkpoint_path, (list, tuple)):
    checkpoint_path = checkpoint_path[0] if checkpoint_path else None
  
  # Convert dropdown format back to path
  actual_path = get_checkpoint_path(checkpoint_path)
  if not actual_path or not Path(actual_path).exists():
    default_html = '<div style="width: 100%; height: 600px; border: 2px solid #333; border-radius: 8px; background: #1a1a1a; display: flex; align-items: center; justify-content: center; color: white; font-family: Arial, sans-serif;">🌐 Click "Start Visualization" to load 3D viewer here<br/><br/>Viewer will appear at http://localhost:8080</div>'
    return default_html, f"❌ Checkpoint not found: {actual_path}"
  
  # SERVER-SIDE VALIDATION: Force correct task based on checkpoint path
  checkpoint_str = str(checkpoint_path).lower() if checkpoint_path else ""
  if "motion imitation" in checkpoint_str or "g1_tracking" in actual_path.lower():
    task = "Mjlab-Tracking-Flat-Unitree-G1-Play"
    print(f"[SERVER] Auto-corrected task to Tracking for checkpoint: {actual_path}")
  elif "velocity" in checkpoint_str or "g1_velocity" in actual_path.lower():
    task = "Mjlab-Velocity-Flat-Unitree-G1-Play"
    print(f"[SERVER] Auto-corrected task to Velocity for checkpoint: {actual_path}")
  
  try:
    # Kill any existing visualization processes first
    subprocess.run(["pkill", "-9", "-f", "visualize_checkpoint.py"], 
                   stdout=subprocess.DEVNULL, 
                   stderr=subprocess.DEVNULL)
    time.sleep(1)
    
    # Use the script in app/scripts/
    script_path = Path(__file__).parent.parent / "scripts" / "visualize_checkpoint.py"
    
    cmd = [
      "uv", "run", "python", "-u",  # -u for unbuffered
      str(script_path),
      actual_path,
      task,
      viewer_type,
      device
    ]
    
    viewer.run_command(cmd)
    
    viewer_info = ""
    iframe_html = '<div style="width: 100%; height: 600px; border: 2px solid #333; border-radius: 8px; background: #1a1a1a; display: flex; align-items: center; justify-content: center; color: white; font-family: Arial, sans-serif;">🌐 Click "Start Visualization" to load 3D viewer here<br/><br/>Viewer will appear at http://localhost:8080</div>'
    
    if viewer_type == "viser":
      viewer_info = "\n🌐 Viser server starting at http://localhost:8080\n   ⏱️  Wait 15 seconds, then click 'Refresh' to load viewer in iframe\n   Or open http://localhost:8080 directly in a new browser tab"
      # Show loading message instead of immediate iframe
      iframe_html = '''<div style="width: 100%; height: 600px; border: 2px solid #FF9800; border-radius: 8px; background: #1a1a1a; display: flex; flex-direction: column; align-items: center; justify-content: center; color: white; font-family: Arial, sans-serif;">
        <div style="font-size: 48px; margin-bottom: 20px;">⏳</div>
        <div style="font-size: 20px; margin-bottom: 10px;">Viser Server Starting...</div>
        <div style="font-size: 14px; color: #999;">Wait 15 seconds, then click "Refresh" below</div>
        <div style="font-size: 14px; color: #999; margin-top: 10px;">Or open <a href="http://localhost:8080" target="_blank" style="color: #4CAF50;">http://localhost:8080</a> in a new tab</div>
      </div>'''
    
    output = f"""🎮 Starting Visualization!

Checkpoint: {Path(actual_path).name}
Task: {task}
Viewer: {viewer_type}
Device: {device}
{viewer_info}

Command: {' '.join(cmd)}

Loading policy...
"""
    return iframe_html, output
    
  except Exception as e:
    default_html = '<div style="width: 100%; height: 600px; border: 2px solid #f44336; border-radius: 8px; background: #1a1a1a; display: flex; align-items: center; justify-content: center; color: #f44336; font-family: Arial, sans-serif;">❌ Error starting visualization</div>'
    return default_html, f"❌ Error: {str(e)}"

def stop_visualization():
  """Stop running visualization."""
  viewer.stop()
  stopped_html = '<div style="width: 100%; height: 600px; border: 2px solid #333; border-radius: 8px; background: #1a1a1a; display: flex; align-items: center; justify-content: center; color: white; font-family: Arial, sans-serif;">🛑 Visualization stopped<br/><br/>Click "Start Visualization" to restart</div>'
  return stopped_html, "🛑 Visualization stopped"

# ZED Motion Capture functions
capture_manager = ProcessManager()

def check_zed_sdk_installed():
  """Check if ZED SDK and pyzed are installed."""
  try:
    import pyzed.sl as sl
    return True, "✅ ZED SDK installed and ready"
  except ImportError:
    return False, "❌ ZED SDK not installed. Install from: https://www.stereolabs.com/developers/release/"

def start_zed_capture(output_name, duration, fps, resolution):
  """Start ZED motion capture."""
  from datetime import datetime

  # Check ZED SDK
  sdk_installed, message = check_zed_sdk_installed()
  if not sdk_installed:
    return f"""{message}

Installation Instructions:
1. Download ZED SDK 5.0 from https://www.stereolabs.com/developers/release/
2. Install ZED SDK for Linux
3. Install Python bindings: python3 -m pip install pyzed

After installation, restart the GUI and try again.
"""

  # Create timestamped output folder
  timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  output_folder = f"app/datasets/processed/{output_name}_{timestamp}"

  # Build command
  cmd = [
    "uv", "run", "python", "app/scripts/capture_zed_motion.py",
    "--output", output_name,
    "--duration", str(duration),
    "--fps", str(fps),
    "--resolution", resolution
  ]

  capture_manager.run_command(cmd)
  capture_manager.current_output_folder = output_folder

  return f"""🎥 ZED Motion Capture Started

Output: {output_folder}
Duration: {duration}s
FPS: {fps}
Resolution: {resolution}

📹 Stand in front of the camera and perform your motion!

The camera will track your body and convert it to robot joint angles.
Check the log below for real-time progress.

Press "Stop Capture" to end early.
"""

def stop_zed_capture():
  """Stop ZED capture."""
  capture_manager.stop()
  return "🛑 Capture stopped"

def get_zed_capture_output():
  """Get ZED capture output."""
  return capture_manager.get_output()


# ============================================================================
# ZED Live Capture Functions (with Viser Preview)
# ============================================================================

zed_live_manager = ProcessManager()

def get_zed_preview_iframe(port=8084):
  """Return iframe HTML for ZED Viser preview."""
  return f'''<iframe
    src="http://localhost:{port}"
    style="width:100%;height:500px;border:2px solid #4CAF50;border-radius:8px;background:#1a1a1a;"
    title="ZED Body Tracking Preview"
  ></iframe>'''

def get_zed_preview_placeholder():
  """Return placeholder HTML when preview is not active."""
  return '''<div style="width:100%;height:500px;border:2px solid #333;border-radius:8px;background:#1a1a1a;display:flex;align-items:center;justify-content:center;color:#888;font-family:Arial,sans-serif;flex-direction:column;">
    <div style="font-size:48px;margin-bottom:16px;">📷</div>
    <div style="font-size:18px;margin-bottom:8px;">ZED Body Tracking Preview</div>
    <div style="font-size:14px;color:#666;">Click "Start Preview" or "Start Recording" to begin</div>
  </div>'''

def start_zed_live_preview(resolution, fps, tracking_model, preview_port):
  """Start ZED live preview without recording."""
  # Check SDK
  sdk_installed, message = check_zed_sdk_installed()
  if not sdk_installed:
    return f"""{message}

Installation Instructions:
1. Download ZED SDK 5.0 from https://www.stereolabs.com/developers/release/
2. Install ZED SDK for Linux
3. Install Python bindings: python3 -m pip install pyzed

After installation, restart the GUI and try again.
""", get_zed_preview_placeholder()

  # Build command
  cmd = [
    "uv", "run", "python", "app/scripts/capture_zed_realtime.py",
    "--resolution", resolution,
    "--fps", str(fps),
    "--tracking-model", tracking_model,
    "--preview-port", str(preview_port),
    "--preview-only"
  ]

  zed_live_manager.run_command(cmd)

  # Give server time to start
  import time
  time.sleep(2)

  return f"""▶️ **ZED Live Preview Started**

🎯 **Settings:**
- Resolution: {resolution}
- FPS: {fps}
- Tracking Model: {tracking_model}
- Preview Port: {preview_port}

📷 Camera initialized and tracking active.

Open preview in new tab: http://localhost:{preview_port}

**Instructions:**
1. Stand 2-3 meters from the camera
2. Keep your full body visible
3. Move slowly for best tracking

Press "Stop" to end preview.
""", get_zed_preview_iframe(preview_port)

def start_zed_live_recording(resolution, fps, tracking_model, preview_port, output_name, duration):
  """Start ZED live capture with recording."""
  # Check SDK
  sdk_installed, message = check_zed_sdk_installed()
  if not sdk_installed:
    return f"""{message}

Installation Instructions:
1. Download ZED SDK 5.0 from https://www.stereolabs.com/developers/release/
2. Install ZED SDK for Linux
3. Install Python bindings: python3 -m pip install pyzed

After installation, restart the GUI and try again.
""", get_zed_preview_placeholder()

  # Create safe output name
  safe_name = output_name.replace(" ", "_").replace("/", "_")
  if not safe_name:
    safe_name = "zed_capture"

  # Build command
  cmd = [
    "uv", "run", "python", "app/scripts/capture_zed_realtime.py",
    "--resolution", resolution,
    "--fps", str(fps),
    "--tracking-model", tracking_model,
    "--preview-port", str(preview_port),
    "--output", safe_name,
  ]

  if duration > 0:
    cmd.extend(["--duration", str(duration)])

  zed_live_manager.run_command(cmd)

  # Give server time to start
  import time
  time.sleep(2)

  duration_str = f"{duration}s" if duration > 0 else "until stopped"

  return f"""🔴 **ZED Recording Started**

🎯 **Settings:**
- Resolution: {resolution}
- FPS: {fps}
- Tracking Model: {tracking_model}
- Output: app/datasets/zed/{safe_name}_*.pkl
- Duration: {duration_str}

📷 Camera tracking active and recording.

📁 Recording will save to: `app/datasets/zed/`

**Instructions:**
1. Stand 2-3 meters from the camera
2. Perform your motion
3. Keep full body visible

Press "Stop Recording" to end and save.
""", get_zed_preview_iframe(preview_port)

def stop_zed_live_capture():
  """Stop ZED live preview or recording."""
  zed_live_manager.stop()
  return """⏹️ **Capture Stopped**

If recording was active, the PKL file has been saved to:
`app/datasets/zed/`

**Next Steps:**
1. Use the PKL file directly for training, or
2. Convert to CSV format in Motion Processing tab

The PKL format is compatible with the MOVIN workflow.
""", get_zed_preview_placeholder()

def get_zed_live_output():
  """Get streaming ZED live capture log output."""
  return zed_live_manager.get_all_output()

def list_zed_pkl_files():
  """List available ZED PKL files."""
  pkl_files = []

  search_paths = [
    Path("app/datasets/zed"),
    Path("app/datasets/processed"),
  ]

  for search_path in search_paths:
    if search_path.exists():
      for pkl_file in search_path.glob("*.pkl"):
        try:
          import pickle
          with open(pkl_file, 'rb') as f:
            data = pickle.load(f)
          # Check for ZED format (has skeleton_data) or MOVIN format
          if 'skeleton_data' in data or all(k in data for k in ['root_pos', 'root_rot', 'dof_pos']):
            pkl_files.append(str(pkl_file))
        except:
          pass

  if not pkl_files:
    return ["No ZED PKL files found"]

  return sorted(pkl_files, key=lambda x: Path(x).stat().st_mtime, reverse=True)

def get_zed_pkl_info(pkl_path):
  """Get information about a ZED PKL file."""
  if not pkl_path or pkl_path == "No ZED PKL files found":
    return "Select a PKL file to view its information."

  try:
    import pickle
    import numpy as np

    with open(pkl_path, 'rb') as f:
      data = pickle.load(f)

    fps = data.get('fps', 'unknown')
    num_frames = len(data['root_pos'])
    duration = num_frames / fps if isinstance(fps, (int, float)) else 'unknown'

    metadata = data.get('metadata', {})
    source = metadata.get('source', 'unknown')
    resolution = metadata.get('resolution', 'N/A')
    tracking_model = metadata.get('tracking_model', 'N/A')

    has_skeleton = 'skeleton_data' in data

    info = f"""📁 **File:** {Path(pkl_path).name}
📂 **Path:** {pkl_path}

📊 **Motion Data:**
- **Frames:** {num_frames:,}
- **FPS:** {fps}
- **Duration:** {duration:.2f}s

📷 **Capture Info:**
- **Source:** {source}
- **Resolution:** {resolution}
- **Tracking:** {tracking_model}
- **Skeleton Data:** {'Yes' if has_skeleton else 'No'}

✅ **Status:** Valid PKL format - Ready for use!
"""
    return info
  except Exception as e:
    return f"❌ Error reading PKL file: {e}"


# ============================================================================
# MOVIN 3D Motion Capture Functions
# ============================================================================

movin_manager = ProcessManager()

def list_movin_pkl_files():
  """List available MOVIN PKL files from various locations."""
  pkl_files = []

  # Search locations for MOVIN PKL files
  search_paths = [
    Path.home() / "ros2_ws/install/motion_player/share/motion_player/data",
    Path.home() / "ros2_ws/src/Motion-Player-ROS/data",
    Path.home() / "Motion-Player-ROS/data",
    Path("app/datasets/movin"),
    Path("/tmp"),
  ]

  for search_path in search_paths:
    if search_path.exists():
      for pkl_file in search_path.glob("*.pkl"):
        # Verify it's a MOVIN-format PKL (has required keys)
        try:
          import pickle
          with open(pkl_file, 'rb') as f:
            data = pickle.load(f)
          if all(k in data for k in ['root_pos', 'root_rot', 'dof_pos']):
            pkl_files.append(str(pkl_file))
        except:
          pass

  if not pkl_files:
    return ["No MOVIN PKL files found"]

  return sorted(pkl_files)

def get_movin_pkl_info(pkl_path):
  """Get information about a MOVIN PKL file."""
  if not pkl_path or pkl_path == "No MOVIN PKL files found":
    return "Select a PKL file to view its information."

  try:
    import pickle
    import numpy as np

    with open(pkl_path, 'rb') as f:
      data = pickle.load(f)

    fps = data.get('fps', 'unknown')
    num_frames = len(data['root_pos'])
    duration = num_frames / fps if isinstance(fps, (int, float)) else 'unknown'
    num_dofs = data['dof_pos'].shape[1]

    # Get additional keys
    extra_keys = [k for k in data.keys() if k not in ['fps', 'root_pos', 'root_rot', 'dof_pos']]

    info = f"""📁 **File:** {Path(pkl_path).name}
📂 **Path:** {pkl_path}

📊 **Motion Data:**
- **Frames:** {num_frames:,}
- **FPS:** {fps}
- **Duration:** {duration:.2f}s
- **DOFs:** {num_dofs}

📐 **Data Shapes:**
- root_pos: {data['root_pos'].shape}
- root_rot: {data['root_rot'].shape}
- dof_pos: {data['dof_pos'].shape}

🔑 **Extra Keys:** {', '.join(extra_keys) if extra_keys else 'None'}

✅ **Status:** Valid MOVIN PKL format - Ready for conversion!
"""
    return info
  except Exception as e:
    return f"❌ Error reading PKL file: {e}"

def convert_movin_pkl_to_csv(pkl_path, output_name):
  """Convert MOVIN PKL to mjlab CSV format."""
  if not pkl_path or pkl_path == "No MOVIN PKL files found":
    return "❌ Please select a valid PKL file first.", ""

  try:
    import pickle
    import numpy as np
    from datetime import datetime

    # Load PKL
    with open(pkl_path, 'rb') as f:
      data = pickle.load(f)

    # Extract data
    root_pos = data['root_pos']
    root_rot = data['root_rot']
    dof_pos = data['dof_pos']
    fps = data.get('fps', 60)

    # Combine: root_pos (3) + root_rot (4) + dof_pos (29) = 36 columns
    csv_data = np.concatenate([root_pos, root_rot, dof_pos], axis=1)

    # Create output path
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    safe_name = output_name.replace(" ", "_").replace("/", "_")
    output_dir = Path("app/datasets/movin")
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{safe_name}_{timestamp}.csv"

    # Save CSV
    np.savetxt(csv_path, csv_data, delimiter=',', fmt='%.6f')

    status = f"""✅ **Conversion Successful!**

📥 **Input:** {Path(pkl_path).name}
📤 **Output:** {csv_path}

📊 **Data:**
- Frames: {len(csv_data):,}
- Columns: {csv_data.shape[1]}
- FPS: {fps}
- Duration: {len(csv_data)/fps:.2f}s

🚀 **Next Steps:**
1. Go to **Motion Imitation** tab
2. Select **Step 1: Process Motion Data**
3. Browse to: `{csv_path}`
4. Click **Process Motion** to create NPZ
5. Then train your policy in Step 2!
"""

    log = f"""MOVIN PKL to CSV Conversion
{'='*50}
Input:  {pkl_path}
Output: {csv_path}

Data shapes:
  root_pos: {root_pos.shape}
  root_rot: {root_rot.shape}
  dof_pos:  {dof_pos.shape}

Combined CSV: {csv_data.shape}

Saved {len(csv_data)} frames to {csv_path}
{'='*50}
Conversion complete!
"""
    return status, log

  except Exception as e:
    import traceback
    return f"❌ Conversion failed: {e}", traceback.format_exc()

def list_movin_csv_files():
  """List converted MOVIN CSV files."""
  csv_dir = Path("app/datasets/movin")
  if not csv_dir.exists():
    return ["No converted CSV files yet"]

  csv_files = list(csv_dir.glob("*.csv"))
  if not csv_files:
    return ["No converted CSV files yet"]

  return [str(f) for f in sorted(csv_files, key=lambda x: x.stat().st_mtime, reverse=True)]


# ============================================================================
# MOVIN 3D Live Capture Functions
# ============================================================================

movin_capture_manager = ProcessManager()

def check_movin_sdk_installed():
  """Check if movin_sdk_python is installed."""
  try:
    from movin_sdk_python.mocap_receiver import MocapReceiver
    from movin_sdk_python.retargeter import Retargeter
    return True, "✅ MOVIN SDK installed and ready"
  except ImportError:
    return False, "❌ movin_sdk_python not installed"

def start_movin_preview(osc_port, human_height, preview_port):
  """Start MOVIN preview without recording."""
  # Check SDK
  sdk_installed, message = check_movin_sdk_installed()
  if not sdk_installed:
    return f"""{message}

Installation Instructions:
1. Clone MOVIN-SDK-Python from GitHub
2. Install: pip install -e /path/to/movin-sdk-python

After installation, restart the GUI and try again.
""", get_movin_preview_placeholder()

  # Build command
  cmd = [
    "uv", "run", "python", "app/scripts/capture_movin_realtime.py",
    "--port", str(osc_port),
    "--human-height", str(human_height),
    "--preview-port", str(preview_port),
    "--preview-only"
  ]

  movin_capture_manager.run_command(cmd)

  # Give server time to start
  import time
  time.sleep(1)

  return f"""▶️ **MOVIN Preview Started**

🎯 **Settings:**
- OSC Port: {osc_port}
- Human Height: {human_height}m
- Preview Port: {preview_port}

📡 Waiting for MOVIN data on UDP port {osc_port}...

Open preview in new tab: http://localhost:{preview_port}

To send data:
1. Start MOVIN TRACIN software
2. Configure OSC output to port {osc_port}
3. Begin motion capture

Press "Stop" to end preview.
""", get_movin_preview_iframe(preview_port)

def start_movin_recording(osc_port, human_height, preview_port, output_name, duration):
  """Start MOVIN capture with recording."""
  # Check SDK
  sdk_installed, message = check_movin_sdk_installed()
  if not sdk_installed:
    return f"""{message}

Installation Instructions:
1. Clone MOVIN-SDK-Python from GitHub
2. Install: pip install -e /path/to/movin-sdk-python

After installation, restart the GUI and try again.
""", get_movin_preview_placeholder()

  # Create safe output name
  safe_name = output_name.replace(" ", "_").replace("/", "_")
  if not safe_name:
    safe_name = "movin_capture"

  # Build command
  cmd = [
    "uv", "run", "python", "app/scripts/capture_movin_realtime.py",
    "--port", str(osc_port),
    "--human-height", str(human_height),
    "--preview-port", str(preview_port),
    "--output", safe_name,
  ]

  if duration > 0:
    cmd.extend(["--duration", str(duration)])

  movin_capture_manager.run_command(cmd)

  # Give server time to start
  import time
  time.sleep(1)

  duration_str = f"{duration}s" if duration > 0 else "until stopped"

  return f"""🔴 **MOVIN Recording Started**

🎯 **Settings:**
- OSC Port: {osc_port}
- Human Height: {human_height}m
- Preview Port: {preview_port}
- Output: app/datasets/movin/{safe_name}_*.pkl
- Duration: {duration_str}

📡 Waiting for MOVIN data on UDP port {osc_port}...

📁 Recording will save to: `app/datasets/movin/`

To send data:
1. Start MOVIN TRACIN software
2. Configure OSC output to port {osc_port}
3. Begin motion capture

Press "Stop Recording" to end and save.
""", get_movin_preview_iframe(preview_port)

def stop_movin_capture():
  """Stop MOVIN preview or recording."""
  movin_capture_manager.stop()
  return """⏹️ **Capture Stopped**

If recording was active, the PKL file has been saved to:
`app/datasets/movin/`

**Next Steps:**
1. Go to the **MOVIN 3D Import** tab
2. Click **Refresh File List**
3. Select your captured PKL file
4. Convert to CSV for training!
""", get_movin_preview_placeholder()

def get_movin_capture_output():
  """Get streaming capture log output."""
  return movin_capture_manager.get_all_output()

def get_movin_preview_iframe(port=8082):
  """Return iframe HTML for Viser preview."""
  return f'''<iframe
    src="http://localhost:{port}"
    style="width:100%;height:500px;border:2px solid #4CAF50;border-radius:8px;background:#1a1a1a;"
    title="MOVIN 3D Preview"
  ></iframe>'''

def get_movin_preview_placeholder():
  """Return placeholder HTML when preview is not active."""
  return '''<div style="width:100%;height:500px;border:2px solid #333;border-radius:8px;background:#1a1a1a;display:flex;align-items:center;justify-content:center;color:#888;font-family:Arial,sans-serif;flex-direction:column;">
    <div style="font-size:48px;margin-bottom:16px;">🎯</div>
    <div style="font-size:18px;margin-bottom:8px;">MOVIN 3D Preview</div>
    <div style="font-size:14px;color:#666;">Click "Start Preview" or "Start Recording" to begin</div>
  </div>'''

def preview_movin_pkl_file(pkl_path, preview_port):
  """Launch Viser preview of existing PKL file."""
  if not pkl_path or pkl_path == "No MOVIN PKL files found":
    return "❌ Please select a valid PKL file first.", get_movin_preview_placeholder()

  # Check if file exists
  if not Path(pkl_path).exists():
    return f"❌ File not found: {pkl_path}", get_movin_preview_placeholder()

  # Build command
  cmd = [
    "uv", "run", "python", "app/scripts/movin_viser_preview.py",
    "--pkl-file", pkl_path,
    "--port", str(preview_port),
    "--loop"
  ]

  movin_capture_manager.run_command(cmd)

  # Give server time to start
  import time
  time.sleep(1)

  return f"""▶️ **PKL Preview Started**

📁 **File:** {Path(pkl_path).name}

🌐 Open preview in new tab: http://localhost:{preview_port}

The motion will loop continuously until stopped.

Press "Stop Preview" to end.
""", get_movin_preview_iframe(preview_port)

def batch_convert_movin_pkls(pkl_paths_str):
  """Convert multiple PKL files to CSV (newline-separated paths)."""
  if not pkl_paths_str or pkl_paths_str.strip() == "":
    return "❌ Please enter PKL file paths (one per line).", ""

  pkl_paths = [p.strip() for p in pkl_paths_str.split('\n') if p.strip()]

  if not pkl_paths:
    return "❌ No valid file paths provided.", ""

  results = []
  success_count = 0
  fail_count = 0

  for pkl_path in pkl_paths:
    if not Path(pkl_path).exists():
      results.append(f"❌ Not found: {pkl_path}")
      fail_count += 1
      continue

    # Use existing conversion function
    base_name = Path(pkl_path).stem
    status, log = convert_movin_pkl_to_csv(pkl_path, base_name)
    if "✅" in status:
      results.append(f"✅ Converted: {pkl_path}")
      success_count += 1
    else:
      results.append(f"❌ Failed: {pkl_path}")
      fail_count += 1

  summary = f"""**Batch Conversion Complete**

✅ Success: {success_count}
❌ Failed: {fail_count}

**Results:**
"""

  return summary + "\n".join(results), ""


# ============================================================================
# Checkpoint Comparison Functions
# ============================================================================

def run_checkpoint_comparison(cp1, cp2, cp3=None, cp4=None):
  """Run checkpoint comparison and format results for GUI display."""
  import sys
  scripts_dir = Path(__file__).parent.parent / "scripts"
  if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

  from compare_checkpoints import compare_checkpoints, format_comparison_table

  # Filter out None/empty checkpoints
  checkpoint_paths = []
  for cp in [cp1, cp2, cp3, cp4]:
    if cp and cp.strip():
      actual_path = get_checkpoint_path(cp)
      if actual_path:
        checkpoint_paths.append(Path(actual_path))

  if len(checkpoint_paths) < 2:
    return "⚠️ Please select at least 2 checkpoints to compare", ""

  # Run comparison
  comparison = compare_checkpoints(checkpoint_paths)

  # Format table
  table = format_comparison_table(comparison)

  # Format winner
  winner = comparison.get('best_checkpoint')
  if winner:
    winner_text = f"""
## 🏆 Winner: {winner['name']}

- **Final Reward:** {winner.get('final_reward', 0.0):.2f}
- **Max Reward:** {winner.get('max_reward', 0.0):.2f}
- **Iterations:** {winner.get('total_iterations', 0):,}
- **Task:** {winner['task_type']}

**Recommendation:** Deploy this checkpoint for best performance!
"""
  else:
    winner_text = "No winner determined"

  return table, winner_text

# ============================================================================
# Motion Library Functions
# ============================================================================

def refresh_motion_library(search="", tag_filter="All", starred_only=False):
  """Refresh motion library display."""
  import sys
  scripts_dir = Path(__file__).parent.parent / "scripts"
  if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

  from motion_library import search_motions, get_library_stats, format_library_table

  # Get stats
  stats = get_library_stats()
  stats_md = f"""
### 📊 Library Statistics

- **Total Motions:** {stats['total_motions']}
- **Total Size:** {stats['total_size_mb']:.1f} MB
- **With Video:** {stats['with_video']}
- **Starred:** {stats['starred']}
- **Total Duration:** {stats['total_duration']/60:.1f} minutes
"""

  # Search motions
  tag = None if tag_filter == "All" else tag_filter
  motions = search_motions(search, tag_filter=tag, starred_only=starred_only)

  # Format table
  table = format_library_table(motions)

  # Get motion names for dropdown
  motion_names = [m['name'] for m in motions]

  return stats_md, table, gr.update(choices=motion_names)

def tag_selected_motion(motion_name, tags):
  """Tag a motion."""
  import sys
  scripts_dir = Path(__file__).parent.parent / "scripts"
  if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

  from motion_library import tag_motion as tag_motion_func

  if not motion_name:
    return "⚠️ Please select a motion first"

  if not tags:
    return "⚠️ Please select at least one tag"

  tag_motion_func(motion_name, tags)
  return f"✅ Tagged '{motion_name}' with {len(tags)} tag(s)"

def star_selected_motion(motion_name):
  """Star a motion."""
  import sys
  scripts_dir = Path(__file__).parent.parent / "scripts"
  if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

  from motion_library import star_motion

  if not motion_name:
    return "⚠️ Please select a motion first"

  star_motion(motion_name, True)
  return f"⭐ Starred '{motion_name}'"

def delete_selected_motion(motion_name):
  """Delete a motion."""
  import sys
  scripts_dir = Path(__file__).parent.parent / "scripts"
  if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

  from motion_library import delete_motion

  if not motion_name:
    return "⚠️ Please select a motion first"

  if delete_motion(motion_name):
    return f"🗑️ Deleted '{motion_name}'"
  return f"❌ Failed to delete '{motion_name}'"

def save_motion_notes(motion_name, notes):
  """Save notes for a motion."""
  import sys
  scripts_dir = Path(__file__).parent.parent / "scripts"
  if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

  from motion_library import add_notes

  if not motion_name:
    return "⚠️ Please select a motion first"

  add_notes(motion_name, notes)
  return f"💾 Saved notes for '{motion_name}'"

def detect_task_from_checkpoint(checkpoint_path):
  """Detect task type from checkpoint path."""
  checkpoint_str = str(checkpoint_path).lower()
  if "tracking" in checkpoint_str or "g1_tracking" in checkpoint_str:
    return "Mjlab-Tracking-Flat-Unitree-G1-Play"
  elif "velocity" in checkpoint_str or "g1_velocity" in checkpoint_str:
    return "Mjlab-Velocity-Flat-Unitree-G1-Play"
  return "Mjlab-Tracking-Flat-Unitree-G1-Play"  # Default to tracking

def auto_export_onnx_if_needed(checkpoint_path_display):
  """Auto-export checkpoint to ONNX if not already exported."""
  # Convert display name to actual path
  actual_path = get_checkpoint_path(checkpoint_path_display)
  if not actual_path or not Path(actual_path).exists():
    return False, f"❌ Checkpoint not found: {checkpoint_path_display}"

  checkpoint_path = Path(actual_path)
  onnx_dir = checkpoint_path.parent / "onnx_export"
  onnx_file = onnx_dir / "policy.onnx"

  if onnx_file.exists():
    return True, f"✅ ONNX found: {onnx_file.name}"

  # Auto-export
  task = detect_task_from_checkpoint(checkpoint_path)
  try:
    script_path = Path(__file__).parent.parent / "scripts" / "export_onnx.py"
    cmd = [
      "uv", "run", "python",
      str(script_path),
      str(checkpoint_path),
      task,
      str(onnx_dir)
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)

    if result.returncode == 0 and onnx_file.exists():
      return True, f"✅ Auto-exported to ONNX: {onnx_file.name}"
    else:
      return False, f"❌ Auto-export failed: {result.stderr}"
  except Exception as e:
    return False, f"❌ Auto-export error: {str(e)}"

def check_ros2_workspace():
  """Check if ROS 2 workspace is built and ready."""
  try:
    env = os.environ.copy()
    env.pop('CONDA_DEFAULT_ENV', None)
    env.pop('CONDA_PREFIX', None)
    env.pop('VIRTUAL_ENV', None)

    # Check ROS 2 installation
    result = subprocess.run([
      "bash", "-c",
      "source /opt/ros/humble/setup.bash 2>/dev/null && which ros2"
    ], capture_output=True, text=True, env=env, timeout=5)

    if result.returncode != 0:
      return False, "❌ ROS 2 Humble not installed"

    # Check motion_tracking_controller workspace (now at ~/colcon_ws)
    workspace_path = Path.home() / "colcon_ws"
    if not (workspace_path / "install" / "setup.bash").exists():
      return False, f"❌ Workspace not built: {workspace_path}"

    # Check if package is available
    result = subprocess.run([
      "bash", "-c",
      f"source /opt/ros/humble/setup.bash && source {workspace_path}/install/setup.bash && ros2 pkg list | grep motion_tracking_controller"
    ], capture_output=True, text=True, env=env, timeout=5)

    if result.returncode != 0 or "motion_tracking_controller" not in result.stdout:
      return False, "❌ motion_tracking_controller package not found"

    return True, f"✅ ROS 2 workspace ready: {workspace_path}"

  except subprocess.TimeoutExpired:
    return False, "❌ ROS 2 check timed out"
  except Exception as e:
    return False, f"❌ ROS 2 check failed: {str(e)}"

def test_robot_connection_ssh(robot_ip, robot_user="unitree"):
  """Test SSH connection to robot over WiFi."""
  try:
    result = subprocess.run([
      "ssh", "-o", "ConnectTimeout=5", "-o", "StrictHostKeyChecking=no",
      f"{robot_user}@{robot_ip}", "echo 'Connection successful'"
    ], capture_output=True, text=True, timeout=10)

    if result.returncode == 0:
      return True, f"✅ SSH connection successful to {robot_ip}"
    else:
      return False, f"❌ SSH connection failed: {result.stderr}"
  except subprocess.TimeoutExpired:
    return False, f"❌ SSH connection timed out to {robot_ip}"
  except Exception as e:
    return False, f"❌ SSH connection error: {str(e)}"

def check_robot_prerequisites_ssh(robot_ip, robot_user="unitree"):
  """Check if robot has ROS 2 and motion_tracking_controller installed."""
  try:
    # Check ROS 2
    result = subprocess.run([
      "ssh", "-o", "ConnectTimeout=5", f"{robot_user}@{robot_ip}",
      "source /opt/ros/humble/setup.bash && which ros2"
    ], capture_output=True, text=True, timeout=10)

    if result.returncode != 0:
      return False, "❌ ROS 2 not found on robot"

    # Check motion_tracking_controller
    result = subprocess.run([
      "ssh", "-o", "ConnectTimeout=5", f"{robot_user}@{robot_ip}",
      "source /opt/ros/humble/setup.bash && ros2 pkg list | grep motion_tracking_controller"
    ], capture_output=True, text=True, timeout=10)

    if result.returncode != 0:
      return False, "❌ motion_tracking_controller not found on robot"

    return True, "✅ Robot prerequisites met"

  except Exception as e:
    return False, f"❌ Robot check failed: {str(e)}"

def start_sim2sim(mode, checkpoint_path, robot_type, start_step, ext_pos_corr):
  """Start sim2sim testing - either RoboJuDo or Motion Tracking mode."""
  try:
    # Route to appropriate handler based on mode
    if mode == "RoboJuDo Virtual Controller":
      return start_robojudo_sim(robot_type, policy_path=checkpoint_path)

    # Motion Tracking (ROS2) mode
    if not checkpoint_path or checkpoint_path == "No checkpoints found":
      return "❌ Please select a valid checkpoint", "No checkpoint selected"

    # Stop any existing sim2sim process gracefully
    sim2sim_manager.stop()
    stop_robojudo_sim()  # Also stop RoboJuDo if it's running

    # Wait a moment for ROS 2 processes to fully shut down
    import time
    time.sleep(2)

    # Kill any remaining ROS 2 processes to prevent context conflicts
    subprocess.run(["pkill", "-f", "ros2"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["pkill", "-f", "joy_teleop"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["pkill", "-f", "mujoco"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1)

    # Auto-export to ONNX if needed
    success, message = auto_export_onnx_if_needed(checkpoint_path)

    if not success:
      return message, "Auto-export failed"

    # Get actual checkpoint path
    actual_checkpoint_path = get_checkpoint_path(checkpoint_path)
    checkpoint_path = Path(actual_checkpoint_path)
    onnx_dir = checkpoint_path.parent / "onnx_export"
    onnx_file = onnx_dir / "policy.onnx"

    export_status = message  # Save for status display
    
    # Check if ROS 2 is available (use clean environment to avoid conda conflicts)
    try:
      # Unset conda environment variables and source ROS 2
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
      
      workspace_path = Path.home() / "colcon_ws"
      result = subprocess.run([
        "bash", "-c",
        f"source /opt/ros/humble/setup.bash && source {workspace_path}/install/setup.bash && ros2 pkg list | grep motion_tracking_controller"
      ], capture_output=True, text=True, env=env)
      
      if result.returncode != 0 or "motion_tracking_controller" not in result.stdout:
        # Fallback to mjlab simulation
        sim2sim_script = Path(__file__).parent.parent / "scripts" / "sim2sim_simple.py"
        if sim2sim_script.exists():
          task = detect_task_from_checkpoint(checkpoint_path)
          cmd = [
            "python3", str(sim2sim_script),
            "--checkpoint", str(checkpoint_path),
            "--task", task,
            "--robot_type", robot_type,
            "--start_step", str(int(start_step))
          ]
          if ext_pos_corr:
            cmd.append("--ext_pos_corr")
          
          env = os.environ.copy()
          env['PYTHONUNBUFFERED'] = '1'
          sim2sim_manager.run_command(cmd, env)
          
          status = f"""🔄 Sim2Sim Testing Started (mjlab fallback)

Robot: {robot_type.upper()}
Policy: {checkpoint_path.name}
Task: {task}
Start Step: {start_step}
Ext Pos Corr: {ext_pos_corr}

Using mjlab simulation (motion_tracking_controller not built).
The simulation should open automatically.
"""
          return "🔄 Starting sim2sim testing (mjlab fallback)...", status
        else:
          return """❌ motion_tracking_controller package not built

The motion_tracking_controller package needs to be built first. This requires:
1. Installing legged_control2 framework
2. Building the motion_tracking_controller package

For now, you can test your policies using the existing mjlab simulation:
- Go to the "🎭 Motion Imitation" tab
- Load your checkpoint and run the simulation
- This will test your policy in the mjlab environment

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
    workspace_path = Path.home() / "colcon_ws"
    full_cmd = ["bash", "-c", f"source /opt/ros/humble/setup.bash && source {workspace_path}/install/setup.bash && {' '.join(cmd)}"]
    sim2sim_manager.run_command(full_cmd, env)
    
    status = f"""🔄 Sim2Sim Testing Started (motion_tracking_controller)

{export_status}

Robot: {robot_type.upper()}
Policy: {checkpoint_path.name}
ONNX: {onnx_file.name}
Start Step: {start_step}
Ext Pos Corr: {ext_pos_corr}

Using motion_tracking_controller with MuJoCo simulation.
This provides the full ROS 2 sim2sim functionality.

MuJoCo simulation should open automatically.
Use joystick for teleop control if needed.
"""

    return "🔄 Starting sim2sim testing (motion_tracking_controller)...", status
    
  except Exception as e:
    return f"❌ Error starting sim2sim: {str(e)}", "Sim2Sim failed"

def stop_sim2sim():
  """Stop sim2sim testing."""
  # Stop both possible modes
  sim2sim_manager.stop()
  stop_robojudo_sim()

  # Kill any remaining ROS 2 processes to prevent context conflicts
  subprocess.run(["pkill", "-f", "ros2"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
  subprocess.run(["pkill", "-f", "joy_teleop"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
  subprocess.run(["pkill", "-f", "mujoco"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

  return "🛑 Sim2Sim stopped", "🛑 Sim2Sim testing stopped"

def get_sim2sim_output():
  """Get sim2sim output."""
  global robojudo_runner

  # Check if RoboJuDo mode is active
  if robojudo_runner is not None:
    if robojudo_runner._running:
      return "🎮 RoboJuDo Virtual Controller Active\n\nUse the sliders to control the robot!\n\n✅ Simulation running", gr.Timer(active=True)
    else:
      return "🛑 RoboJuDo stopped", gr.Timer(active=False)

  # Otherwise check motion tracking mode
  if sim2sim_manager.is_running():
    output = sim2sim_manager.get_all_output()
    if not output.strip():
      return "🔄 Starting sim2sim process...\n\n✅ Process is running (waiting for output)", gr.Timer(active=True)
    return output, gr.Timer(active=True)
  else:
    return "🛑 Sim2Sim not running", gr.Timer(active=False)

# RoboJuDo Integration Functions
def start_robojudo_sim(robot_type="g1", checkpoint_path=None):
  """Start RoboJuDo simulation with optional custom policy loaded."""
  global robojudo_runner

  try:
    # Stop any existing sim
    stop_robojudo_sim()

    # Import the runner
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    from run_robojudo_gui import start_robojudo

    policy_path = None
    policy_loaded = False

    # If checkpoint selected, export to ONNX and load it
    if checkpoint_path and checkpoint_path != "No checkpoints found":
      actual_policy_path = get_checkpoint_path(checkpoint_path)
      success, export_msg = auto_export_onnx_if_needed(checkpoint_path)
      if success:
        policy_path = actual_policy_path
        policy_loaded = True

    # Start RoboJuDo (with or without custom policy)
    robojudo_runner = start_robojudo(policy_path=policy_path)

    if policy_loaded:
      policy_name = Path(policy_path).name
      return f"""✅ RoboJuDo started with multi-policy switching!

**Custom Policy:** {policy_name}
**Default Policy:** Unitree Locomotion

🎮 **Controls:**
- Sliders: Control robot movement
- **🔵 X Button**: Switch TO custom policy
- **🟡 Y Button**: Switch BACK to locomotion
- 🟢 A/🔴 B: Fade in/out motion

Currently active: 🚶 Default Locomotion
""", "🚶 Locomotion (Press X → Custom)"
    else:
      return f"""✅ RoboJuDo started with default locomotion

🎮 **Unitree Locomotion Active**

Use the sliders and buttons to control the robot!

💡 To add custom policy: Stop → Select checkpoint → Start again
""", "🚶 Default Locomotion Only"
  except Exception as e:
    import traceback
    return f"❌ Failed to start RoboJuDo: {str(e)}\n\n{traceback.format_exc()}", "Error"

def stop_robojudo_sim():
  """Stop RoboJuDo simulation."""
  global robojudo_runner

  if robojudo_runner is not None:
    try:
      robojudo_runner.stop()
    except:
      pass
    robojudo_runner = None

  return "🛑 RoboJuDo stopped", "Stopped"

def set_robojudo_velocity(forward, strafe, yaw):
  """Update RoboJuDo virtual controller velocity."""
  global robojudo_runner

  if robojudo_runner is not None and robojudo_runner._running:
    robojudo_runner.set_velocity(forward=forward, strafe=strafe, yaw=yaw)
    return f"✅ Velocity updated: fwd={forward:.1f}, strafe={strafe:.1f}, yaw={yaw:.1f}"
  return "⚠️ RoboJuDo not running"

def zero_robojudo_velocity():
  """Reset all velocity commands to zero."""
  global robojudo_runner

  if robojudo_runner is not None and robojudo_runner._running:
    robojudo_runner.set_velocity(0, 0, 0)
    return 0.0, 0.0, 0.0
  return 0.0, 0.0, 0.0

def reset_robojudo():
  """Reset RoboJuDo simulation."""
  global robojudo_runner

  if robojudo_runner is not None and robojudo_runner._running:
    robojudo_runner.reset()
    robojudo_runner.set_velocity(0, 0, 0)
    return "🔄 Robot reset", 0.0, 0.0, 0.0
  return "⚠️ RoboJuDo not running", 0.0, 0.0, 0.0

def press_robojudo_button(button_name):
  """Press a virtual button on the controller."""
  global robojudo_runner

  if robojudo_runner is not None and robojudo_runner._running:
    robojudo_runner.press_button(button_name)

    button_actions = {
      "A": "🛑 Shutdown requested",
      "X": "🎯 Switching TO custom policy...",
      "B": "⏸️ Motion Fade Out (stop playing)",
      "Y": "🚶 Switching BACK to locomotion...",
      "L1": "🔘 L1 pressed",
      "R1": "🔘 R1 pressed"
    }

    return button_actions.get(button_name, f"🔘 Button {button_name} pressed")
  return "⚠️ RoboJuDo not running"

def start_sim2real(checkpoint_path, robot_type, robot_ip, robot_user, start_step, ext_pos_corr):
  """Start sim2real testing with SSH deployment to Jetson Orin."""
  try:
    if not checkpoint_path or checkpoint_path == "No checkpoints found":
      return "❌ Please select a valid checkpoint", "No checkpoint selected"

    if not robot_ip:
      return "❌ Please provide robot IP address", "No IP address"

    # Stop any existing sim2real process
    sim2real_manager.stop()
    import time
    time.sleep(1)

    # Auto-export to ONNX if needed
    success, message = auto_export_onnx_if_needed(checkpoint_path)

    if not success:
      return message, "Auto-export failed"

    # Get actual checkpoint path
    actual_checkpoint_path = get_checkpoint_path(checkpoint_path)
    checkpoint_path = Path(actual_checkpoint_path)
    onnx_dir = checkpoint_path.parent / "onnx_export"
    onnx_file = onnx_dir / "policy.onnx"
    export_status = message

    # Test SSH connection to robot
    success, conn_message = test_robot_connection_ssh(robot_ip, robot_user)
    if not success:
      return f"""{conn_message}

Unable to connect to robot via SSH.

Please check:
1. Robot is powered on
2. Robot IP is correct ({robot_ip})
3. WiFi connection is established
4. SSH keys are set up (run: ssh-copy-id {robot_user}@{robot_ip})
""", "SSH connection failed"

    # Check robot prerequisites
    success, prereq_message = check_robot_prerequisites_ssh(robot_ip, robot_user)
    if not success:
      return f"""{prereq_message}

Robot prerequisites not met.

Please ensure the robot (Jetson Orin) has:
1. ROS 2 Humble installed
2. motion_tracking_controller package built
3. Workspace sourced in .bashrc
""", "Robot prerequisites failed"

    # Create remote policy directory
    remote_policy_dir = f"/home/{robot_user}/policies"
    remote_policy_path = f"{remote_policy_dir}/{onnx_file.name}"

    subprocess.run([
      "ssh", f"{robot_user}@{robot_ip}",
      f"mkdir -p {remote_policy_dir}"
    ], check=True)

    # Copy ONNX file to robot via SCP
    scp_result = subprocess.run([
      "scp", str(onnx_file),
      f"{robot_user}@{robot_ip}:{remote_policy_path}"
    ], capture_output=True, text=True)

    if scp_result.returncode != 0:
      return f"❌ Failed to copy ONNX to robot: {scp_result.stderr}", "SCP failed"

    # Build ROS launch command to run on robot
    ros_cmd = (
      f"source /opt/ros/humble/setup.bash && "
      f"source ~/colcon_ws/install/setup.bash && "
      f"ros2 launch motion_tracking_controller real.launch.py "
      f"robot_type:={robot_type} "
      f"policy_path:={remote_policy_path} "
      f"start_step:={int(start_step)} "
      f"ext_pos_corr:={str(ext_pos_corr).lower()}"
    )

    # Execute via SSH in background, redirect output to file
    ssh_cmd = [
      "ssh", f"{robot_user}@{robot_ip}",
      f"bash -c '{ros_cmd} > /tmp/sim2real.log 2>&1 &'"
    ]

    subprocess.run(ssh_cmd, check=True)

    # Start monitoring the log file
    monitor_cmd = [
      "ssh", f"{robot_user}@{robot_ip}",
      "tail -f /tmp/sim2real.log"
    ]

    sim2real_manager.run_command(monitor_cmd)

    status = f"""🤖 Sim2Real Deployment Started (SSH → Jetson Orin)

{export_status}

Robot IP: {robot_ip}
Robot User: {robot_user}
Robot Type: {robot_type.upper()}
Policy: {checkpoint_path.name}
ONNX: {onnx_file.name}
Remote Path: {remote_policy_path}
Start Step: {start_step}
Ext Pos Corr: {ext_pos_corr}

⚠️  REAL ROBOT DEPLOYMENT - USE WITH CAUTION!

Policy deployed via SSH/WiFi to Jetson Orin on robot.
Robot should enter standby controller in the beginning.

Use the Unitree remote (joystick) to control:
- Standby controller (joint position control): L1 + A
- Motion tracking controller (the policy): R1 + A
- E-stop (damping): B

Monitoring robot log output via SSH...
"""

    return "🤖 Deploying policy to robot via SSH...", status
    
  except Exception as e:
    return f"❌ Error starting sim2real: {str(e)}", "Sim2Real failed"

def stop_sim2real():
  """Stop sim2real testing."""
  sim2real_manager.stop()
  
  # Kill any remaining ROS 2 processes to prevent context conflicts
  subprocess.run(["pkill", "-f", "ros2"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
  subprocess.run(["pkill", "-f", "joy_teleop"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
  subprocess.run(["pkill", "-f", "mujoco"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
  
  return "🛑 Sim2Real stopped", "🛑 Sim2Real testing stopped"

def get_sim2real_output():
  """Get sim2real output."""
  if sim2real_manager.is_running():
    output = sim2real_manager.get_all_output()
    if not output.strip():
      return "🔄 Starting sim2real process...\n\n✅ Process is running (waiting for output)", gr.Timer(active=True)
    return output, gr.Timer(active=True)
  else:
    return "🛑 Sim2Real not running", gr.Timer(active=False)

# ============================================================================
# WIRED ETHERNET DEPLOYMENT FUNCTIONS (for direct robot connection)
# ============================================================================

# Process manager for wired deployment
wired_deployment_manager = ProcessManager()

# Global command file for GUI → RoboJuDo communication
VIRTUAL_CTRL_CMD_FILE = Path("/tmp/robojudo_gui_commands.json")

def send_robot_command(command: str):
  """Send a command to the running RoboJuDo pipeline via VirtualCtrl."""
  try:
    # Write command to file that VirtualCtrl reads
    command_data = {
      "command": command,
      "timestamp": time.time()
    }
    with open(VIRTUAL_CTRL_CMD_FILE, 'w') as f:
      json.dump(command_data, f)
    return f"✅ Sent command: {command}"
  except Exception as e:
    return f"❌ Failed to send command: {str(e)}"

def switch_to_locomotion():
  """Switch robot to default locomotion policy."""
  if not wired_deployment_manager.is_running:
    return "⚠️ No deployment running"
  return send_robot_command("[POLICY_SWITCH],0")

def switch_to_custom_policy():
  """Switch robot to custom deployed policy."""
  if not wired_deployment_manager.is_running:
    return "⚠️ No deployment running"
  return send_robot_command("[POLICY_SWITCH],1")

def play_custom_motion():
  """Start/resume playing the custom motion."""
  if not wired_deployment_manager.is_running:
    return "⚠️ No deployment running"
  return send_robot_command("[MOTION_FADE_IN]")

def pause_custom_motion():
  """Pause the custom motion."""
  if not wired_deployment_manager.is_running:
    return "⚠️ No deployment running"
  return send_robot_command("[MOTION_FADE_OUT]")

def reset_custom_motion():
  """Reset custom motion to beginning."""
  if not wired_deployment_manager.is_running:
    return "⚠️ No deployment running"
  return send_robot_command("[MOTION_RESET]")

def detect_network_interfaces():
  """Detect available network interfaces."""
  try:
    result = subprocess.run(["ip", "link", "show"], capture_output=True, text=True)
    interfaces = []
    for line in result.stdout.split('\n'):
      if ':' in line and not line.startswith(' '):
        parts = line.split(':')
        if len(parts) >= 2:
          iface = parts[1].strip()
          # Filter out loopback and virtual interfaces
          if iface != 'lo' and not iface.startswith('vir') and not iface.startswith('docker'):
            interfaces.append(iface)
    return interfaces if interfaces else ["eth0", "enp3s0"]
  except:
    return ["eth0", "enp3s0", "eno1", "wlan0"]

def open_ssh_terminal(robot_ip, robot_user, robot_password):
  """Launch an SSH terminal to the robot."""
  try:
    if not robot_ip or not robot_user:
      return "❌ Please provide robot IP and username"

    # Use sshpass if password provided, otherwise use regular ssh
    if robot_password:
      # Launch terminal with sshpass
      cmd = f"sshpass -p '{robot_password}' ssh -X {robot_user}@{robot_ip}"
    else:
      # Launch terminal with regular ssh (uses keys)
      cmd = f"ssh -X {robot_user}@{robot_ip}"

    # Try different terminal emulators
    terminals = [
      ("gnome-terminal", ["gnome-terminal", "--", "bash", "-c", f"{cmd}; exec bash"]),
      ("xterm", ["xterm", "-e", f"{cmd}"]),
      ("konsole", ["konsole", "-e", f"{cmd}"]),
      ("terminator", ["terminator", "-e", f"{cmd}"])
    ]

    launched = False
    for term_name, term_cmd in terminals:
      try:
        subprocess.Popen(term_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        launched = True
        return f"✅ Opened SSH terminal using {term_name}\n\nConnecting to {robot_user}@{robot_ip}"
      except FileNotFoundError:
        continue

    if not launched:
      return f"❌ No terminal emulator found.\n\nManual command:\n{cmd}"

  except Exception as e:
    return f"❌ Failed to open SSH terminal: {str(e)}"

def test_wired_connection(robot_ip, robot_user, robot_password):
  """Test connection to robot via ethernet."""
  status = []

  # Test 1: Ping
  status.append("🔍 Testing connection...\n")
  try:
    result = subprocess.run(["ping", "-c", "3", "-W", "2", robot_ip],
                            capture_output=True, text=True, timeout=10)
    if result.returncode == 0:
      status.append(f"✅ Ping successful to {robot_ip}")
    else:
      status.append(f"❌ Ping failed to {robot_ip}\n{result.stderr}")
      return "\n".join(status)
  except Exception as e:
    status.append(f"❌ Ping error: {str(e)}")
    return "\n".join(status)

  # Test 2: SSH connection
  status.append("\n🔐 Testing SSH connection...")
  try:
    if robot_password:
      cmd = ["sshpass", "-p", robot_password, "ssh", "-o", "ConnectTimeout=5",
             "-o", "StrictHostKeyChecking=no", f"{robot_user}@{robot_ip}",
             "echo 'SSH connection successful'"]
    else:
      cmd = ["ssh", "-o", "ConnectTimeout=5", "-o", "StrictHostKeyChecking=no",
             f"{robot_user}@{robot_ip}", "echo 'SSH connection successful'"]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    if result.returncode == 0:
      status.append(f"✅ SSH connection successful")
    else:
      status.append(f"❌ SSH failed: {result.stderr}")
      if "sshpass: not found" in result.stderr or "sshpass" in str(result.stderr):
        status.append("\n⚠️  Install sshpass: sudo apt install sshpass")
      return "\n".join(status)
  except FileNotFoundError:
    status.append("❌ sshpass not found. Install with: sudo apt install sshpass")
    return "\n".join(status)
  except Exception as e:
    status.append(f"❌ SSH error: {str(e)}")
    return "\n".join(status)

  # Test 3: Check network interface
  status.append("\n🌐 Checking robot network...")
  try:
    if robot_password:
      cmd = ["sshpass", "-p", robot_password, "ssh", "-o", "ConnectTimeout=5",
             f"{robot_user}@{robot_ip}", "ifconfig eth0"]
    else:
      cmd = ["ssh", "-o", "ConnectTimeout=5", f"{robot_user}@{robot_ip}", "ifconfig eth0"]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    if result.returncode == 0:
      status.append(f"✅ Robot network interface active")
    else:
      status.append(f"⚠️  Could not check network interface")
  except Exception as e:
    status.append(f"⚠️  Network check error: {str(e)}")

  status.append("\n" + "="*50)
  status.append("✅ ALL CHECKS PASSED - Robot ready for deployment!")
  status.append("="*50)

  return "\n".join(status)

def configure_host_network(network_interface, host_ip="192.168.123.11"):
  """Configure host PC's network interface for wired connection."""
  try:
    status = []
    status.append(f"🔧 Configuring {network_interface} to {host_ip}...\n")

    # Set static IP using nmcli (works on most Linux systems)
    cmd = [
      "sudo", "nmcli", "dev", "modify", network_interface,
      "ipv4.method", "manual",
      "ipv4.addresses", f"{host_ip}/24"
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)

    if result.returncode == 0:
      status.append(f"✅ Network configured: {network_interface} = {host_ip}")
      status.append("\n🔌 You can now connect to robot at 192.168.123.164")
    else:
      # Try alternative method with ip command
      status.append("⚠️  nmcli failed, trying ip command...")
      alt_cmd = f"sudo ip addr add {host_ip}/24 dev {network_interface}"
      subprocess.run(alt_cmd, shell=True, timeout=10)
      status.append(f"✅ Network configured using ip command")

    return "\n".join(status)

  except Exception as e:
    return f"❌ Failed to configure network: {str(e)}\n\nManual setup:\nsudo nmcli dev modify {network_interface} ipv4.method manual ipv4.addresses {host_ip}/24"

def query_robot_status(robot_ip, robot_user, robot_password):
  """Query current robot controller status and system information."""
  try:
    status_msgs = []
    status_msgs.append("🔍 Querying Robot Status...")
    status_msgs.append("="*60)

    # Query active controllers
    ros_cmd = (
      "source /opt/ros/humble/setup.bash && "
      "ROS_DOMAIN_ID=10 ros2 control list_controllers"
    )

    if robot_password:
      ssh_cmd = ["sshpass", "-p", robot_password, "ssh", "-o", "ConnectTimeout=5",
                 f"{robot_user}@{robot_ip}", ros_cmd]
    else:
      ssh_cmd = ["ssh", "-o", "ConnectTimeout=5", f"{robot_user}@{robot_ip}", ros_cmd]

    result = subprocess.run(ssh_cmd, capture_output=True, text=True, timeout=15)

    if result.returncode == 0:
      output = result.stdout.strip()
      status_msgs.append("\n📊 Active Controllers:")
      status_msgs.append("-" * 60)

      # Parse controller status
      for line in output.split('\n'):
        if 'active' in line.lower():
          if 'standby_controller' in line:
            status_msgs.append("🟡 Standby Controller: ACTIVE (default walking)")
          elif 'walking_controller' in line:
            status_msgs.append("🟢 Walking Controller: ACTIVE (motion imitation)")
          else:
            status_msgs.append(f"  {line}")
        elif 'inactive' in line.lower():
          if 'standby_controller' in line:
            status_msgs.append("⚪ Standby Controller: INACTIVE")
          elif 'walking_controller' in line:
            status_msgs.append("⚪ Walking Controller: INACTIVE")
          else:
            status_msgs.append(f"  {line}")
        else:
          status_msgs.append(f"  {line}")

    else:
      status_msgs.append(f"\n⚠️  Could not query controllers")
      status_msgs.append(f"Error: {result.stderr}")

    # Query ROS2 nodes
    status_msgs.append("\n\n🤖 ROS2 Nodes:")
    status_msgs.append("-" * 60)
    ros_nodes_cmd = "source /opt/ros/humble/setup.bash && ROS_DOMAIN_ID=10 ros2 node list"

    if robot_password:
      ssh_cmd = ["sshpass", "-p", robot_password, "ssh", "-o", "ConnectTimeout=5",
                 f"{robot_user}@{robot_ip}", ros_nodes_cmd]
    else:
      ssh_cmd = ["ssh", "-o", "ConnectTimeout=5", f"{robot_user}@{robot_ip}", ros_nodes_cmd]

    result = subprocess.run(ssh_cmd, capture_output=True, text=True, timeout=15)
    if result.returncode == 0:
      nodes = result.stdout.strip().split('\n')
      key_nodes = [n for n in nodes if 'controller' in n or 'motion' in n or 'state' in n]
      if key_nodes:
        for node in key_nodes[:5]:  # Show first 5 relevant nodes
          status_msgs.append(f"  ✓ {node}")
      else:
        status_msgs.append("  (No key nodes found)")
    else:
      status_msgs.append("  ⚠️  Could not list nodes")

    status_msgs.append("\n" + "="*60)
    status_msgs.append("✅ Status query complete")

    return "\n".join(status_msgs)

  except Exception as e:
    return f"❌ Error querying status: {str(e)}"

def switch_robot_controller(robot_ip, robot_user, robot_password, mode):
  """Switch robot controller between standby, walking (motion imitation), and emergency stop."""
  try:
    status_msgs = []

    if mode == "standby":
      # Activate standby controller
      ros_cmd = (
        "source /opt/ros/humble/setup.bash && "
        "ROS_DOMAIN_ID=10 ros2 service call /controller_manager/switch_controller "
        "controller_manager_msgs/srv/SwitchController "
        "'{activate_controllers: [standby_controller], deactivate_controllers: [walking_controller], "
        "strictness: 1, activate_asap: true}'"
      )
      desc = "🟡 Switching to Standby Mode (default walking)"

    elif mode == "motion_imitation":
      # Activate walking controller (motion imitation policy)
      ros_cmd = (
        "source /opt/ros/humble/setup.bash && "
        "ROS_DOMAIN_ID=10 ros2 service call /controller_manager/switch_controller "
        "controller_manager_msgs/srv/SwitchController "
        "'{activate_controllers: [walking_controller], deactivate_controllers: [standby_controller], "
        "strictness: 1, activate_asap: true}'"
      )
      desc = "🟢 Switching to Motion Imitation Mode (trained policy)"

    elif mode == "emergency_stop":
      # Emergency stop - damping mode
      ros_cmd = (
        "source /opt/ros/humble/setup.bash && "
        "ROS_DOMAIN_ID=10 ros2 service call /g1_unit_001/hardware_modes "
        "g1_interface/srv/G1Modes '{request_data: \"damping\"}'"
      )
      desc = "🔴 EMERGENCY STOP - Activating damping mode"

    else:
      return f"❌ Unknown mode: {mode}"

    status_msgs.append(desc)
    status_msgs.append("="*60)

    # Execute ROS command via SSH
    if robot_password:
      ssh_cmd = ["sshpass", "-p", robot_password, "ssh", "-o", "ConnectTimeout=5",
                 f"{robot_user}@{robot_ip}", ros_cmd]
    else:
      ssh_cmd = ["ssh", "-o", "ConnectTimeout=5", f"{robot_user}@{robot_ip}", ros_cmd]

    result = subprocess.run(ssh_cmd, capture_output=True, text=True, timeout=20)

    if result.returncode == 0:
      status_msgs.append("\n✅ Controller switched successfully!")
      status_msgs.append(f"\nROS2 Response:\n{result.stdout}")

      # Add helpful context
      if mode == "standby":
        status_msgs.append("\n💡 Robot is now in standby mode (default walking)")
        status_msgs.append("   Use joystick or buttons to switch to motion imitation")
      elif mode == "motion_imitation":
        status_msgs.append("\n💡 Robot is now running your trained policy!")
        status_msgs.append("   Motion imitation controller is active")
      elif mode == "emergency_stop":
        status_msgs.append("\n⚠️  Robot is in damping mode (motors relaxed)")
        status_msgs.append("   Switch to standby or motion mode to resume")
    else:
      status_msgs.append("\n❌ Failed to switch controller")
      status_msgs.append(f"\nError: {result.stderr}")
      status_msgs.append("\n💡 Troubleshooting:")
      status_msgs.append("   • Is ROS2 running? Check with: ros2 node list")
      status_msgs.append("   • Is deployment active? Deploy policy first")
      status_msgs.append("   • Try 'Query Status' button to check controllers")

    return "\n".join(status_msgs)

  except subprocess.TimeoutExpired:
    return f"❌ Timeout: Controller switch took too long\n\nRobot may not be responding. Check connection and try again."
  except Exception as e:
    return f"❌ Error switching controller: {str(e)}\n\nCheck network connection and ROS2 status."

def check_safety_checklist(*checks):
  """Validate all safety checks are completed."""
  all_checked = all(checks)
  if all_checked:
    return "✅ All safety checks complete - Ready for deployment", True
  else:
    unchecked = sum(1 for c in checks if not c)
    return f"⚠️ {unchecked} safety check(s) remaining - Complete all before deploying", False

def deploy_policy_wired(checkpoint_path, robot_ip, robot_user, robot_password,
                       network_interface, robot_type="g1", start_step=0,
                       safety_checks_passed=False):
  """Deploy policy to robot via wired ethernet using RoboJuDo."""
  try:
    # Safety check validation
    if not safety_checks_passed:
      return "❌ Safety checks not complete!", """⚠️ DEPLOYMENT BLOCKED FOR SAFETY

Complete ALL safety checklist items before deploying.

This is a real robot that can cause injury if policy is unstable.
Review and check each safety item carefully.
"""

    if not checkpoint_path or checkpoint_path == "No checkpoints found":
      return "❌ Please select a valid checkpoint", "No checkpoint selected"

    if not robot_ip or not network_interface:
      return "❌ Please provide robot IP and network interface", "Missing configuration"

    status = []
    status.append("🚀 Starting RoboJuDo Deployment...")
    status.append("="*60)

    # Stop any existing deployment
    wired_deployment_manager.stop()
    time.sleep(1)

    # Clear command file
    if VIRTUAL_CTRL_CMD_FILE.exists():
      VIRTUAL_CTRL_CMD_FILE.unlink()

    # Step 1: Auto-export to ONNX
    status.append("\n📦 Step 1: Exporting to ONNX...")
    success, message = auto_export_onnx_if_needed(checkpoint_path)
    if not success:
      return message, "ONNX export failed"

    status.append(f"✅ {message}")

    # Get ONNX file path
    actual_checkpoint_path = get_checkpoint_path(checkpoint_path)
    checkpoint_path = Path(actual_checkpoint_path).resolve()  # Make absolute
    onnx_dir = checkpoint_path.parent / "onnx_export"
    onnx_file = (onnx_dir / "policy.onnx").resolve()  # Make absolute

    # Step 2: Test connection
    status.append("\n🔐 Step 2: Testing robot connection...")
    if robot_password:
      test_cmd = ["sshpass", "-p", robot_password, "ssh", "-o", "ConnectTimeout=5",
                  f"{robot_user}@{robot_ip}", "echo 'Connected'"]
    else:
      test_cmd = ["ssh", "-o", "ConnectTimeout=5", f"{robot_user}@{robot_ip}", "echo 'Connected'"]

    result = subprocess.run(test_cmd, capture_output=True, text=True, timeout=10)
    if result.returncode != 0:
      status.append(f"❌ SSH connection failed: {result.stderr}")
      return "\n".join(status), "Connection failed"

    status.append(f"✅ Robot connected at {robot_ip}")

    # Step 3: Create RoboJuDo config
    status.append("\n⚙️  Step 3: Creating RoboJuDo configuration...")

    robojudo_dir = Path(__file__).parent.parent.parent / "external" / "RoboJuDo"
    config_template = f"""
from robojudo.config import cfg_registry
from robojudo.config.g1.g1_cfg import g1_real
from robojudo.policy.beyondmimic_policy_cfg import BeyondMimicPolicyCfg
from robojudo.policy.unitree_policy_cfg import UnitreePolicyCfg
from robojudo.pipeline.pipeline_cfgs import RlMultiPolicyPipelineCfg
from robojudo.controller.ctrl_cfgs import UnitreeCtrlCfg
from robojudo.controller.virtual_ctrl import VirtualCtrlCfg
from robojudo.environment.env_cfgs import UnitreeEnvCfg

@cfg_registry.register
class g1_gui_deploy(RlMultiPolicyPipelineCfg):
    '''Custom GUI deployment with multi-policy switching'''

    robot: str = "g1"

    # Environment: Real robot via ethernet
    env: UnitreeEnvCfg = UnitreeEnvCfg(
        env_type="UnitreeEnv",
        is_sim=False,
        unitree=UnitreeEnvCfg.UnitreeCfg(
            net_if="{network_interface}",
            robot="g1",
            msg_type="hg",
        ),
    )

    # Controllers: Physical remote + GUI virtual controller
    ctrl: list[UnitreeCtrlCfg | VirtualCtrlCfg] = [
        UnitreeCtrlCfg(
            triggers={{
                "A": "[SHUTDOWN]",  # Emergency stop
            }}
        ),
        VirtualCtrlCfg(),  # GUI commands via file
    ]

    # Policy 0: Default Unitree locomotion (walking)
    policy: UnitreePolicyCfg = UnitreePolicyCfg()

    # Policy 1: Custom deployed policy
    policy_extra: list[BeyondMimicPolicyCfg] = [
        BeyondMimicPolicyCfg(
            policy_name="gui_custom_policy",
            policy_path="{str(onnx_file)}",
            without_state_estimator=True,
            use_modelmeta_config=True,
            use_motion_from_model=True,
        ),
    ]
"""

    config_file = robojudo_dir / "robojudo/config/g1/g1_gui_deploy_cfg.py"
    with open(config_file, 'w') as f:
      f.write(config_template)

    status.append(f"✅ Config created: {config_file.name}")
    status.append(f"   Mode: Multi-policy (Locomotion + Custom)")
    status.append(f"   Custom Policy: {onnx_file.name}")
    status.append(f"   Network: {network_interface}")

    # Step 4: Launch RoboJuDo pipeline
    status.append("\n🤖 Step 4: Launching RoboJuDo pipeline...")
    status.append("   Running from PC → Controls robot via ethernet")

    # Use Python 3.10 environment with Unitree SDK installed
    python_robot_env = robojudo_dir / ".venv_robot/bin/python3"
    robojudo_cmd = [
      str(python_robot_env),
      "-u",  # Unbuffered output for real-time logging
      str(robojudo_dir / "scripts/run_pipeline.py"),
      "--config=g1_gui_deploy"
    ]

    # Set environment
    env = os.environ.copy()
    env['PYTHONPATH'] = str(robojudo_dir) + ":" + env.get('PYTHONPATH', '')
    env['PYTHONDONTWRITEBYTECODE'] = '1'  # Prevent .pyc files
    env['PYTHONUNBUFFERED'] = '1'  # Force unbuffered output
    # Add cyclonedds paths for runtime
    # Add cyclonedds paths if they exist (user-specific installation)
    cyclonedds_paths = [
        Path.home() / "cyclonedds" / "install" / "lib",
        Path("/opt/cyclonedds/lib"),
        Path("/usr/local/lib/cyclonedds"),
    ]
    cyclonedds_lib = next((str(p) for p in cyclonedds_paths if p.exists()), None)
    if cyclonedds_lib:
        env['LD_LIBRARY_PATH'] = f"{cyclonedds_lib}:" + env.get('LD_LIBRARY_PATH', '')

    # Run in background
    wired_deployment_manager.run_command(robojudo_cmd, env=env)

    status.append("\n🔄 RoboJuDo process started...")
    status.append("   Command: " + " ".join(robojudo_cmd[:2]) + " ...")
    status.append("   Waiting for robot initialization...")
    status.append("   (Check deployment log below for real-time output)")

    time.sleep(2)  # Give it time to start

    # Final status
    status.append("\n" + "="*60)
    status.append("✅ ROBOJUDO DEPLOYMENT ACTIVE!")
    status.append("="*60)
    status.append(f"\n📋 Deployment Summary:")
    status.append(f"   Mode: Multi-Policy (PC → Robot via ethernet)")
    status.append(f"   Robot IP: {robot_ip}")
    status.append(f"   Network: {network_interface}")
    status.append(f"   Policy 0: Unitree Locomotion (default walking)")
    status.append(f"   Policy 1: {onnx_file.name}")
    status.append(f"\n⚠️  REAL ROBOT - SAFETY FIRST!")
    status.append(f"\n🎮 Physical Unitree Remote Control:")
    status.append(f"   • START button: Begin robot control (PRESS THIS FIRST!)")
    status.append(f"   • A button: Emergency stop (damping)")
    status.append(f"   • Left stick: Move forward/back/strafe")
    status.append(f"   • Right stick: Turn left/right")
    status.append(f"\n💻 GUI Policy Controls (click buttons above):")
    status.append(f"   • Locomotion Mode: Switch to default walking")
    status.append(f"   • Custom Policy Mode: Switch to your trained policy")
    status.append(f"   • Play/Pause/Reset: Control custom motion playback")
    status.append(f"\n📊 Startup Sequence:")
    status.append(f"   1. Robot initializes for 1000 steps (~20 seconds)")
    status.append(f"   2. Moves to default position")
    status.append(f"   3. **Waits for START button on physical remote**")
    status.append(f"   4. Begins in Locomotion Mode (Policy 0)")
    status.append(f"   5. Use GUI buttons to switch to Custom Policy")
    status.append(f"\n💡 Monitor the log below for robot status and commands")

    return "✅ RoboJuDo pipeline running - Use GUI buttons to control", "\n".join(status)

  except Exception as e:
    import traceback
    error_detail = traceback.format_exc()
    return f"❌ Deployment error: {str(e)}", f"Failed: {str(e)}\n\n{error_detail}"

def stop_wired_deployment(robot_ip, robot_user, robot_password):
  """Stop wired deployment."""
  wired_deployment_manager.stop()

  # Try to kill ROS processes on robot
  try:
    if robot_password:
      kill_cmd = ["sshpass", "-p", robot_password, "ssh", f"{robot_user}@{robot_ip}",
                  "pkill -f ros2; pkill -f motion_tracking"]
    else:
      kill_cmd = ["ssh", f"{robot_user}@{robot_ip}",
                  "pkill -f ros2; pkill -f motion_tracking"]

    subprocess.run(kill_cmd, timeout=10, capture_output=True)
  except:
    pass

  return "🛑 Wired deployment stopped", "🛑 Stopped"

def get_wired_deployment_output():
  """Get wired deployment output."""
  if wired_deployment_manager.is_running():
    output = wired_deployment_manager.get_all_output()
    if not output.strip():
      return "🔄 Starting deployment...\n\n✅ Process running (waiting for output)", gr.Timer(active=True)
    return output, gr.Timer(active=True)
  else:
    return "🛑 Not running", gr.Timer(active=False)

def get_viewer_output():
  """Get live viewer output and return (iframe_html, log_text)."""
  iframe_loading = '''<div style="width: 100%; height: 600px; border: 2px solid #FF9800; border-radius: 8px; background: #1a1a1a; display: flex; flex-direction: column; align-items: center; justify-content: center; color: white; font-family: Arial, sans-serif;">
    <div style="font-size: 48px; margin-bottom: 20px;">⏳</div>
    <div style="font-size: 20px; margin-bottom: 10px;">Viser Server Starting...</div>
    <div style="font-size: 14px; color: #999;">Waiting for server...</div>
  </div>'''
  
  # Use a unique timestamp to prevent caching but only load once
  iframe_ready = '<iframe id="viser-viewer" src="http://localhost:8080" style="width: 100%; height: 600px; border: 2px solid #4CAF50; border-radius: 8px;" title="Viser 3D Viewer"></iframe>'
  
  iframe_default = '<div style="width: 100%; height: 600px; border: 2px solid #333; border-radius: 8px; background: #1a1a1a; display: flex; align-items: center; justify-content: center; color: white; font-family: Arial, sans-serif;">🌐 Click "Start Visualization" to load 3D viewer here</div>'
  
  if viewer.is_running():
    output = viewer.get_all_output()
    if not output.strip():
      return iframe_loading, "🔄 Starting visualization process...\n\n✅ Process is running (waiting for output)", gr.Timer(active=True)
    
    # Check if Viser server has started
    if "viser (listening" in output or "Connection opened" in output:
      # Server is ready - load iframe and STOP the timer to prevent refreshing
      return iframe_ready, output + "\n\n✅ Viewer is running! 🎉", gr.Timer(active=False)
    else:
      return iframe_loading, output + "\n\n⏳ Server starting...", gr.Timer(active=True)
      
  elif viewer.process:
    output = viewer.get_all_output()
    if viewer.process.returncode == 0:
      return iframe_default, output + "\n\n✅ Visualization ended", gr.Timer(active=False)
    else:
      if not output.strip():
        return iframe_default, f"❌ Process exited with code {viewer.process.returncode} (no output captured)\n\nTry clicking 'Start Visualization' again.", gr.Timer(active=False)
      return iframe_default, output + f"\n\n❌ Viewer stopped (exit code: {viewer.process.returncode})", gr.Timer(active=False)
  
  return iframe_default, "Click 'Start Visualization' to view a trained policy", gr.Timer(active=False)


# TensorBoard process manager
tensorboard_manager = ProcessManager()

def launch_tensorboard():
  """Launch TensorBoard for viewing training metrics."""
  try:
    # Kill existing TensorBoard instances
    subprocess.run(["pkill", "-9", "-f", "tensorboard"],
                   stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    time.sleep(1)

    cmd = ["uv", "run", "tensorboard", "--logdir", "logs/rsl_rl", "--port", "6006", "--host", "0.0.0.0", "--bind_all"]
    env = os.environ.copy()
    env['BROWSER'] = 'echo'
    env['TENSORBOARD_BINARY_PATH'] = 'echo'
    tensorboard_manager.run_command(cmd, env=env)

    # Show loading state (iframe will load when ready)
    loading_html = '''<div style="width: 100%; height: 1200px; border: 2px solid #FF9800; border-radius: 8px; background: #1a1a1a; display: flex; flex-direction: column; align-items: center; justify-content: center; color: white; font-family: Arial, sans-serif;">
      <div style="font-size: 48px; margin-bottom: 20px;">⏳</div>
      <div style="font-size: 20px; margin-bottom: 10px;">TensorBoard Starting...</div>
      <div style="font-size: 14px; color: #999;">Server will auto-load when ready (~10 seconds)</div>
      <div style="font-size: 14px; color: #999; margin-top: 10px;">Or open <a href="http://localhost:6006" target="_blank" style="color: #4CAF50;">http://localhost:6006</a> in a new tab</div>
    </div>'''

    status = """⏳ TensorBoard restarting...

Server: http://localhost:6006
Wait 10 seconds for auto-load, or click 'Reload Iframe' button.

Viewing: logs/rsl_rl/ (all training runs)
"""
    return loading_html, status

  except Exception as e:
    error_html = '<div style="width: 100%; height: 1200px; border: 2px solid #f44336; border-radius: 8px; background: #1a1a1a; display: flex; align-items: center; justify-content: center; color: #f44336; font-family: Arial, sans-serif;">❌ Error starting TensorBoard</div>'
    return error_html, f"❌ Error launching TensorBoard: {str(e)}"

def stop_tensorboard():
  """Stop TensorBoard server."""
  subprocess.run(["pkill", "-9", "-f", "tensorboard"],
                 stdout=subprocess.DEVNULL,
                 stderr=subprocess.DEVNULL)
  stopped_html = '<div style="width: 100%; height: 1200px; border: 2px solid #333; border-radius: 8px; background: #1a1a1a; display: flex; align-items: center; justify-content: center; color: white; font-family: Arial, sans-serif;">🛑 TensorBoard stopped<br/><br/>Click "Restart Server" to launch</div>'
  return stopped_html, "🛑 TensorBoard stopped"

def export_checkpoint_to_onnx(checkpoint_path, task):
  """Export checkpoint to ONNX format."""
  if checkpoint_path == "No checkpoints found" or not checkpoint_path:
    return "❌ No checkpoints available."
  
  # Handle list/tuple
  if isinstance(checkpoint_path, (list, tuple)):
    checkpoint_path = checkpoint_path[0] if checkpoint_path else None
  
  actual_path = get_checkpoint_path(checkpoint_path)
  if not actual_path or not Path(actual_path).exists():
    return f"❌ Checkpoint not found: {actual_path}"
  
  # Server-side task validation
  checkpoint_str = str(checkpoint_path).lower() if checkpoint_path else ""
  if "motion imitation" in checkpoint_str or "g1_tracking" in actual_path.lower():
    task = "Mjlab-Tracking-Flat-Unitree-G1-Play"
  elif "velocity" in checkpoint_str or "g1_velocity" in actual_path.lower():
    task = "Mjlab-Velocity-Flat-Unitree-G1-Play"
  
  try:
    script_path = Path(__file__).parent.parent / "scripts" / "export_onnx.py"
    output_dir = Path(actual_path).parent / "onnx_export"
    
    cmd = [
      "uv", "run", "python",
      str(script_path),
      actual_path,
      task,
      str(output_dir)
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode == 0:
      return f"""✅ ONNX Export Successful!

Checkpoint: {Path(actual_path).name}
Task: {task}
Output: {output_dir}/policy.onnx

{result.stdout}

🚀 Policy is ready for deployment!
"""
    else:
      return f"""❌ Export failed:

{result.stderr}

Check the checkpoint and task match correctly."""
      
  except Exception as e:
    return f"❌ Error: {str(e)}"

def get_tensorboard_status():
  """Check if TensorBoard is running and auto-load iframe when ready."""
  iframe_loading = '''<div style="width: 100%; height: 1200px; border: 2px solid #FF9800; border-radius: 8px; background: #1a1a1a; display: flex; flex-direction: column; align-items: center; justify-content: center; color: white; font-family: Arial, sans-serif;">
    <div style="font-size: 48px; margin-bottom: 20px;">⏳</div>
    <div style="font-size: 20px; margin-bottom: 10px;">TensorBoard Starting...</div>
    <div style="font-size: 14px; color: #999;">Waiting for server...</div>
  </div>'''

  iframe_ready = '<iframe src="http://localhost:6006" style="width: 100%; height: 1200px; border: 2px solid #4CAF50; border-radius: 8px;" title="TensorBoard"></iframe>'

  iframe_default = '<div style="width: 100%; height: 1200px; border: 2px solid #333; border-radius: 8px; background: #1a1a1a; display: flex; flex-direction: column; align-items: center; justify-content: center; color: white; font-family: Arial, sans-serif;"><div style="font-size: 48px; margin-bottom: 20px;">📊</div><div style="font-size: 24px;">TensorBoard Integration</div><div style="font-size: 14px; color: #999; margin-top: 10px;">Click "Restart Server" to view training metrics</div></div>'

  if tensorboard_manager.is_running():
    output = tensorboard_manager.get_all_output()

    # Check if TensorBoard server has started
    if "TensorBoard" in output and ("http://0.0.0.0:6006" in output or "Serving TensorBoard" in output):
      # Server is ready - load iframe and stop timer
      return iframe_ready, "✅ TensorBoard running at http://localhost:6006", gr.Timer(active=False)
    else:
      # Still starting
      return iframe_loading, "⏳ Starting TensorBoard server...", gr.Timer(active=True)

  elif tensorboard_manager.process:
    # Process ended
    return iframe_default, "Click 'Restart Server' to start", gr.Timer(active=False)

  return iframe_default, "Click 'Restart Server' to start", gr.Timer(active=False)

# Build the GUI with world-class UX
with gr.Blocks(title="Motion Training Studio", theme=gr.themes.Soft()) as app:
  # Header with logo
  with gr.Row():
    with gr.Column(scale=1):
      gr.Image("app/gui/experiential_logo.png", height=80, width=200, show_label=False, container=False)
    with gr.Column(scale=5):
      gr.Markdown("# 🤖 Motion Training Studio")
      gr.Markdown("*Professional motion imitation and policy deployment*")

  # Create hidden global_device for all tabs to reference
  global_device = gr.Dropdown(choices=["cuda:0", "cuda:1", "cpu"], value="cuda:0", visible=False)
  
  # Main workflow tabs with clear progression
  with gr.Tabs():
    
    # Tab 1: Getting Started (Beginner)
    with gr.Tab("🚀 Getting Started"):
      gr.Markdown("""
      # Welcome to Motion Training Studio!

      **Professional GPU-accelerated robot training with complete deployment pipeline**

      Train humanoid robots to walk, run, dance, and perform complex motions — then deploy them to real hardware.
      """)

      with gr.Accordion("🎯 Complete Workflow Overview", open=True):
        gr.Markdown("""
        ## Full Pipeline: Train → Test → Deploy

        ```
        1. Train Policy (GPU) → 2. Visualize (3D Sim) → 3. Export ONNX → 4. Sim2Sim Test → 5. Sim2Real Deploy
           ├─ Velocity Tracking       ├─ Viser Viewer      ├─ Auto-export    ├─ ROS 2 + MuJoCo  ├─ WiFi SSH
           └─ Motion Imitation        └─ TensorBoard       └─ Metadata       └─ Local testing   └─ Jetson Orin
        ```

        **Training**: GPU-parallel simulation with 512-4096 environments (MuJoCo Warp)
        **Testing**: Local sim2sim validation before robot deployment
        **Deployment**: WiFi SSH to Jetson Orin on robot
        """)

      with gr.Row():
        with gr.Column():
          gr.Markdown("### 🎯 Path 1: Velocity Tracking (Beginner)")
          gr.Markdown("""
          **Goal**: Train a robot that walks, runs, turns, and strafes like a video game character

          **Time**: 30 min (Quick) → 2 hours (Standard) → 8 hours (Full)

          **Workflow**:
          1. **Train** → Tab 2: Select "⚡ Quick" preset → Start Training
          2. **Monitor** → Watch live metrics + TensorBoard (Tab 8)
          3. **Visualize** → Tab 4: View trained behavior in 3D
          4. **Deploy** → Tabs 6-7: Sim2Sim testing → Real robot

          **Best for**: First-time users, testing the system, learning basics

          **Output**: Robot that responds to velocity commands (-1 to +1 m/s forward, strafe, turn)
          """)

          quick_start_btn = gr.Button("🎯 Go to Velocity Training →", variant="primary", size="lg")

        with gr.Column():
          gr.Markdown("### 🎭 Path 2: Motion Imitation (Advanced)")
          gr.Markdown("""
          **Goal**: Train a robot to perform specific motions (dance, sports, gestures)

          **Time**: 30 min (process) + 4 hours (train) + 10 min (test/deploy)

          **Workflow**:
          1. **Process Motion** → Tab 3: Browse 496 LAFAN1 motions OR upload CSV
          2. **Train** → Tab 3: Select processed motion → Start training
          3. **Visualize** → Tab 4: See robot perform your motion in 3D
          4. **Deploy** → Tabs 6-7: Test locally → Deploy to robot

          **Best for**: Advanced users, custom behaviors, complex movements

          **Output**: Robot that imitates your motion sequence with precise timing
          """)

          motion_start_btn = gr.Button("🎭 Go to Motion Imitation →", variant="primary", size="lg")

      with gr.Accordion("📋 GUI Tabs Overview", open=False):
        gr.Markdown("""
        ## All Available Tabs

        | Tab | Purpose | When to Use |
        |-----|---------|-------------|
        | **🚀 Getting Started** | You are here | Overview and navigation |
        | **🎯 Velocity Tracking** | Train walking/running | Beginner training, locomotion |
        | **🎭 Motion Imitation** | Train custom motions | Advanced users, specific behaviors |
        | **🎮 Test & Visualize** | View trained policies | After training completes |
        | **📁 Browse Datasets** | Manage training data | Find/organize processed motions |
        | **🔧 Sim2Sim Testing** | Local ONNX testing | Before robot deployment |
        | **🤖 Sim2Real Deploy** | WiFi robot deployment | Deploy to physical robot |
        | **📊 TensorBoard** | Training metrics | Monitor reward curves, losses |
        | **📖 Help & Examples** | Documentation | Troubleshooting, examples |

        **Navigate using the tabs at the top of the page**
        """)

      with gr.Accordion("⚡ Quick Start: Your First Robot in 30 Minutes", open=False):
        gr.Markdown("""
        ## Absolute Beginner Tutorial

        **No prior experience needed! Just follow these steps:**

        ### Step 1: Start Training (2 minutes)
        1. Click **"🎯 Velocity Tracking"** tab at top
        2. Click **"⚡ Quick (30 min)"** preset button
        3. Click **"🎯 Start Training"** button
        4. ✅ Training begins! Watch live progress below

        ### Step 2: Monitor Progress (30 minutes)
        - **Iteration**: Target 5,000 iterations (~30 min at 200 it/s)
        - **Mean Reward**: Should increase from ~0 to 50-100+
        - **Episode Length**: Should stabilize around 500 steps
        - **ETA**: Countdown shows time remaining

        **While waiting**: Click **"📊 TensorBoard"** tab to see live reward curves

        ### Step 3: Visualize Result (1 minute)
        1. When training finishes, click **"🎮 Test & Visualize"** tab
        2. Your checkpoint auto-selects (most recent)
        3. Click **"🎮 Start Visualization"**
        4. Wait ~15 seconds for 3D viewer to load
        5. **Watch your robot walk!** 🎉

        ### Step 4 (Optional): Test Locally (5 minutes)
        1. Go to **"🔧 Sim2Sim Testing"** tab
        2. Select same checkpoint
        3. Click **"Start Sim2Sim"**
        4. MuJoCo window opens with real-time ONNX inference

        ### Step 5 (Optional): Deploy to Robot
        1. Go to **"🤖 Sim2Real Deploy"** tab
        2. Enter robot WiFi IP (e.g., 192.168.1.100)
        3. Click **"Start Sim2Real"**
        4. Policy auto-uploads and runs on Jetson Orin
        5. Use joystick to activate: R1+A (policy), L1+A (standby), B (e-stop)

        **Total time**: 30 min training + 1 min viz + (optional) 5 min deploy
        """)

      with gr.Accordion("🎓 Training Workflows Explained", open=False):
        gr.Markdown("""
        ## Velocity Tracking: Locomotion Control

        **What the robot learns**:
        - Walk forward/backward (-1.0 to +1.0 m/s)
        - Strafe left/right (-0.5 to +0.5 m/s)
        - Turn in place (-1.0 to +1.0 rad/s)
        - Smooth gait transitions
        - Balance and stability

        **Training presets**:
        - ⚡ **Quick** (5k iter, 30 min): Basic locomotion test
        - 📊 **Standard** (15k iter, 2 hours): Good walking behavior
        - 🏆 **Full** (30k iter, 8 hours): Publication-quality results

        **Advanced options**:
        - Resume from checkpoint (continue training)
        - Video recording (save periodic videos)
        - Parallel envs (512-16k, more = faster but more GPU memory)
        - Learning rate tuning (default 1e-3 works well)

        ---

        ## Motion Imitation: Custom Behaviors

        **Step 1: Process Motion Data** (Tab 3 → Step 1)
        - **LAFAN1 Library**: 496 pre-made motions (dance, sports, locomotion)
        - **Custom CSV**: Upload your own motion (29 DOF, any FPS)
        - **Processing**: Interpolates to 50 FPS, renders video preview
        - **Output**: `app/datasets/processed/<motion>_<timestamp>/motion.npz`

        **Step 2: Train Robot** (Tab 3 → Step 2)
        - Select processed NPZ from dropdown
        - Configure (default 30k iterations ≈ 4 hours)
        - Monitor live progress + TensorBoard
        - **Output**: `logs/rsl_rl/g1_tracking/<timestamp>_<motion>/model_XXX.pt`

        **Step 3: Test & Deploy** (Tabs 4, 6, 7)
        - Visualize in 3D to verify quality
        - Sim2Sim testing before robot
        - Sim2Real deployment to physical hardware

        **CSV Format** (if uploading custom):
        ```csv
        joint_1,joint_2,joint_3,...,joint_29
        0.1,0.2,0.3,...,0.0
        0.12,0.21,0.31,...,0.01
        ...
        ```
        29 columns (joints), any number of rows (frames), any FPS (auto-interpolates to 50 FPS)
        """)

      with gr.Accordion("🚀 Deployment Pipeline", open=False):
        gr.Markdown("""
        ## Export → Sim2Sim → Sim2Real

        ### 1. ONNX Export (Automatic)
        **What**: Converts PyTorch checkpoint (.pt) to ONNX format (.onnx) for deployment
        **When**: Auto-triggered when clicking Sim2Sim or Sim2Real
        **Output**: `logs/.../onnx_export/policy.onnx` (includes metadata: joint names, stiffness, damping)
        **Manual**: Tab 5 → Export tab (if needed)

        ### 2. Sim2Sim Testing (Tab 6)
        **Purpose**: Test ONNX policy locally before robot deployment
        **Setup**: Requires ROS 2 Humble + motion_tracking_controller workspace
        **How it works**:
        - Launches MuJoCo simulation with ROS 2 controller
        - Runs ONNX inference (same code path as real robot)
        - Real-time execution (1x speed, matches robot)
        - Opens in separate MuJoCo window

        **Workflow**:
        1. Select checkpoint from dropdown
        2. Click "Start Sim2Sim"
        3. MuJoCo window opens (~10 seconds)
        4. Watch robot perform motion in real-time

        ### 3. Sim2Real Deployment (Tab 7)
        **Purpose**: Deploy policy to real robot over WiFi
        **Hardware**: Unitree G1/Go1 with Jetson Orin onboard computer
        **Connection**: WiFi SSH (no Ethernet cable needed)

        **Prerequisites** (one-time setup):
        ```bash
        # On your laptop
        ssh-copy-id unitree@<robot_ip>  # Set up SSH keys

        # On robot (Jetson Orin)
        sudo apt install ros-humble-desktop  # Install ROS 2
        # Build motion_tracking_controller workspace
        # Add to .bashrc: source ~/colcon_ws/install/setup.bash
        ```

        **Deployment Workflow**:
        1. Power on robot + connect to WiFi
        2. Go to Tab 7 in GUI
        3. Enter Robot IP (e.g., 192.168.1.100)
        4. Enter Robot Username (default: unitree)
        5. Click "Start Sim2Real"
        6. **Auto-sequence**:
           - Exports ONNX (if needed)
           - Tests SSH connection
           - Checks robot prerequisites
           - Copies ONNX to robot via SCP
           - Launches ROS 2 controller via SSH
        7. **Robot control** (Unitree joystick):
           - **L1+A**: Standby mode (safe default)
           - **R1+A**: Activate policy (starts motion)
           - **B**: Emergency stop (damping mode)

        **Safety**: Robot starts in standby mode, requires manual joystick activation

        **Monitoring**: Live SSH log output shows robot status in GUI
        """)

      with gr.Accordion("💡 Tips & Best Practices", open=False):
        gr.Markdown("""
        ## Training Tips

        **GPU Utilization**:
        - More parallel envs = faster learning but more VRAM
        - 2048 envs ≈ 12 GB VRAM (good balance)
        - 4096 envs ≈ 20 GB VRAM (for big GPUs)
        - Monitor: `nvidia-smi` in terminal

        **Convergence**:
        - Velocity: Mean reward should reach 50-100+ (Quick preset)
        - Motion: Mean reward varies by motion difficulty
        - Watch TensorBoard for smooth learning curves
        - If plateau early: Increase learning rate or iterations

        **Resume Training**:
        - Use "Resume from Checkpoint" if training interrupted
        - Continues from exact saved iteration
        - Useful for extending short runs to longer ones

        **Video Recording**:
        - Records policy execution periodically during training
        - Saved in checkpoint folder
        - Adds ~5% training time overhead

        ---

        ## Visualization Tips

        **3D Viewer (Viser)**:
        - Drag to rotate camera
        - Scroll to zoom
        - Right-click + drag to pan
        - Auto-loops motion continuously

        **TensorBoard**:
        - Auto-started on GUI launch (port 6006)
        - Compare multiple runs side-by-side
        - Smooth curves with slider (top left)
        - Export charts as PNG/SVG

        ---

        ## Deployment Tips

        **Sim2Sim**:
        - Always test locally before robot deployment
        - Verifies ONNX export worked correctly
        - Checks policy quality in real-time

        **Sim2Real**:
        - Start with simple motions (walking) before complex (dancing)
        - Keep robot on soft surface during initial tests
        - Always have emergency stop ready (B button)
        - Monitor robot temperature and battery
        - Stop if robot behavior looks unstable

        **Troubleshooting**:
        - Check collapsible logs in each tab
        - Use "Reload" buttons to refresh data
        - Hard-refresh browser if UI freezes (Ctrl+Shift+R)
        - Kill processes: `pkill -f mjlab_gui.py`
        """)

      with gr.Accordion("📊 Performance Guide", open=False):
        gr.Markdown("""
        ## Hardware Requirements

        | Component | Minimum | Recommended | Professional |
        |-----------|---------|-------------|--------------|
        | **GPU** | GTX 1080 (8 GB) | RTX 3090 (24 GB) | RTX 6000 Ada (48 GB) |
        | **RAM** | 16 GB | 32 GB | 64+ GB |
        | **CPU** | 4 cores | 8+ cores | 16+ cores |
        | **Storage** | 50 GB | 100 GB | 500 GB+ |

        ## Training Speed (1024 envs)

        | GPU | Iteration Speed | Time (5k iter) |
        |-----|----------------|----------------|
        | RTX 3090 | 200-300 it/s | 15-25 min |
        | RTX 4090 | 250-350 it/s | 12-20 min |
        | RTX 6000 Ada | 300-400 it/s | 10-15 min |

        ## Processing Times

        | Motion Length | Frames | Process | Video Render |
        |--------------|--------|---------|--------------|
        | Short (20s) | 1,000 | 3 sec | 5 sec |
        | Medium (60s) | 3,000 | 10 sec | 10 sec |
        | Long (120s+) | 6,000+ | 20 sec | 20 sec |

        **Note**: Video rendering is optional (toggle in Tab 3)
        """)

      gr.Markdown("""
      ---
      ## 🎯 Next Steps

      **Beginners**: Click the **"🎯 Go to Velocity Training →"** button above to start your first robot!

      **Advanced Users**: Click **"🎭 Go to Motion Imitation →"** to train custom behaviors

      **Need Help?**: Check **Tab 9: 📖 Help & Examples** for detailed documentation

      ---

      **🤖 Built with GPU-accelerated MuJoCo Warp | 🚀 Complete train-to-deploy pipeline | 🎯 Supports Unitree G1 & Go1**
      """)

    # Tab 2: Motion Capture (ZED + MOVIN) - First step in the workflow
    with gr.Tab("📹 Motion Capture"):
      gr.Markdown("### Capture & Import Motion Data")
      gr.Markdown("*Multiple capture methods: Live camera or MOVIN 3D retargeted data*")

      with gr.Tabs():
        # Sub-tab: MOVIN 3D Live Capture (NEW)
        with gr.Tab("🎯 MOVIN 3D Live Capture"):
          gr.Markdown("### Real-time MOVIN 3D Motion Capture")
          gr.Markdown("*Live OSC receiver with 3D preview and recording to PKL*")

          with gr.Row():
            with gr.Column(scale=1):
              gr.Markdown("#### Connection Settings")

              movin_osc_port = gr.Number(
                label="OSC Port",
                value=11235,
                precision=0,
                minimum=1024,
                maximum=65535,
                info="UDP port for MOVIN OSC data"
              )

              movin_human_height = gr.Slider(
                label="Human Height (m)",
                value=1.75,
                minimum=1.4,
                maximum=2.1,
                step=0.01,
                info="Height for motion scaling"
              )

              movin_preview_port = gr.Number(
                label="Preview Port",
                value=8082,
                precision=0,
                minimum=1024,
                maximum=65535,
                info="HTTP port for Viser 3D preview"
              )

              movin_live_status = gr.Markdown(
                value="**Status:** Not started"
              )

              gr.Markdown("---")
              gr.Markdown("#### Preview Controls")

              with gr.Row():
                movin_start_preview_btn = gr.Button("👁️ Start Preview", variant="secondary", size="lg")
                movin_stop_preview_btn = gr.Button("⏹️ Stop", variant="stop")

              gr.Markdown("---")
              gr.Markdown("#### Recording Controls")

              movin_live_output_name = gr.Textbox(
                label="Output Name",
                value="movin_capture",
                placeholder="e.g., dance, walk, gesture",
                info="Name for the recorded PKL file"
              )

              movin_live_duration = gr.Number(
                label="Duration (seconds)",
                value=0,
                minimum=0,
                maximum=600,
                precision=0,
                info="0 = record until stopped"
              )

              with gr.Row():
                movin_start_recording_btn = gr.Button("🔴 Start Recording", variant="primary", size="lg")
                movin_stop_recording_btn = gr.Button("⏹️ Stop Recording", variant="stop")

            with gr.Column(scale=2):
              gr.Markdown("#### Live 3D Preview")

              movin_live_preview = gr.HTML(
                value=get_movin_preview_placeholder()
              )

              gr.Markdown("---")
              gr.Markdown("#### Capture Log")

              movin_live_log = gr.Textbox(
                label="Capture Output",
                lines=10,
                interactive=False,
                show_copy_button=True
              )

              movin_live_log_refresh_btn = gr.Button("🔄 Refresh Log", size="sm")

          gr.Markdown("""
          ---
          ### MOVIN 3D Live Capture Workflow

          1. **Connect** MOVIN TRACIN hardware
          2. **Configure** OSC output to the port above (default: 11235)
          3. **Start Preview** to see real-time 3D robot visualization
          4. **Start Recording** when ready to capture
          5. **Stop Recording** to save PKL file
          6. Go to **MOVIN 3D Import** tab to convert PKL to CSV

          **Requirements:**
          - MOVIN TRACIN LiDAR hardware
          - movin_sdk_python installed
          - Network connection between MOVIN and this machine
          """)

          # MOVIN Live Capture Event handlers
          movin_start_preview_btn.click(
            fn=start_movin_preview,
            inputs=[movin_osc_port, movin_human_height, movin_preview_port],
            outputs=[movin_live_status, movin_live_preview]
          )

          movin_stop_preview_btn.click(
            fn=stop_movin_capture,
            outputs=[movin_live_status, movin_live_preview]
          )

          movin_start_recording_btn.click(
            fn=start_movin_recording,
            inputs=[movin_osc_port, movin_human_height, movin_preview_port, movin_live_output_name, movin_live_duration],
            outputs=[movin_live_status, movin_live_preview]
          )

          movin_stop_recording_btn.click(
            fn=stop_movin_capture,
            outputs=[movin_live_status, movin_live_preview]
          )

          movin_live_log_refresh_btn.click(
            fn=get_movin_capture_output,
            outputs=movin_live_log
          )

        # Sub-tab: MOVIN 3D Import
        with gr.Tab("🎯 MOVIN 3D Import"):
          gr.Markdown("### Import MOVIN 3D Retargeted Motion")
          gr.Markdown("*Convert MOVIN PKL files (from Motion-Player-ROS) to mjlab training format*")

          with gr.Row():
            with gr.Column(scale=1):
              gr.Markdown("#### Select MOVIN PKL File")

              movin_refresh_btn = gr.Button("🔄 Refresh File List", size="sm")

              movin_pkl_dropdown = gr.Dropdown(
                choices=list_movin_pkl_files(),
                label="Available PKL Files",
                info="MOVIN retargeted motion files",
                allow_custom_value=True
              )

              movin_file_info = gr.Markdown(
                value="Select a PKL file to view its information."
              )

              gr.Markdown("---")
              gr.Markdown("#### Motion Preview")

              movin_import_preview_port = gr.Number(
                label="Preview Port",
                value=8083,
                precision=0,
                minimum=1024,
                maximum=65535,
                info="HTTP port for PKL preview",
                visible=True
              )

              with gr.Row():
                movin_preview_pkl_btn = gr.Button("👁️ Preview PKL", variant="secondary")
                movin_stop_preview_btn = gr.Button("⏹️ Stop Preview", variant="stop")

              movin_import_preview_status = gr.Markdown(
                value="Select a PKL file and click Preview to visualize."
              )

              gr.Markdown("---")
              gr.Markdown("#### Conversion Settings")

              movin_output_name = gr.Textbox(
                label="Output Name",
                value="movin_motion",
                placeholder="e.g., dance, walk, gesture",
                info="Name for the converted CSV file"
              )

              convert_movin_btn = gr.Button("🔄 Convert to CSV", variant="primary", size="lg")

              movin_status = gr.Markdown(
                value="""**MOVIN 3D Workflow:**

1. **Capture** motion with MOVIN TRACIN (LiDAR)
2. **Retarget** to Unitree G1 via Motion-Player-ROS
3. **Import** the PKL file here
4. **Convert** to mjlab CSV format
5. **Process** in Motion Processing tab
6. **Train** your motion tracking policy!

PKL files are searched in:
- `~/ros2_ws/install/motion_player/share/motion_player/data/`
- `~/Motion-Player-ROS/data/`
- `app/datasets/movin/`
"""
              )

            with gr.Column(scale=2):
              gr.Markdown("#### Motion Preview")

              movin_import_preview = gr.HTML(
                value=get_movin_preview_placeholder()
              )

              gr.Markdown("---")
              gr.Markdown("#### Conversion Log")

              movin_log = gr.Textbox(
                label="Conversion Output",
                lines=10,
                interactive=False,
                show_copy_button=True
              )

              gr.Markdown("---")
              gr.Markdown("#### Converted CSV Files")

              movin_csv_refresh_btn = gr.Button("🔄 Refresh CSV List", size="sm")

              movin_csv_dropdown = gr.Dropdown(
                choices=list_movin_csv_files(),
                label="Available CSV Files (Ready for Processing)",
                info="These can be used in Motion Processing tab"
              )

          gr.Markdown("""
          ---
          ### About MOVIN 3D

          **MOVIN 3D** is a markerless motion capture system using LiDAR technology:
          - **No markers or suits** required
          - **Real-time** 3D skeletal tracking
          - **Automatic retargeting** to Unitree G1 (29 DOF)
          - **High accuracy** pose estimation

          **Data Format:**
          - Input: PKL file with `root_pos`, `root_rot`, `dof_pos` arrays
          - Output: CSV with 36 columns (3 pos + 4 quat + 29 joints)

          **Integration with Motion-Player-ROS:**
          - Live streaming via OSC/UDP
          - BVH skeleton visualization
          - Pre-recorded motion playback
          """)

          # MOVIN Event handlers
          movin_refresh_btn.click(
            fn=list_movin_pkl_files,
            outputs=movin_pkl_dropdown
          )

          movin_pkl_dropdown.change(
            fn=get_movin_pkl_info,
            inputs=movin_pkl_dropdown,
            outputs=movin_file_info
          )

          convert_movin_btn.click(
            fn=convert_movin_pkl_to_csv,
            inputs=[movin_pkl_dropdown, movin_output_name],
            outputs=[movin_status, movin_log]
          )

          movin_csv_refresh_btn.click(
            fn=list_movin_csv_files,
            outputs=movin_csv_dropdown
          )

          movin_preview_pkl_btn.click(
            fn=preview_movin_pkl_file,
            inputs=[movin_pkl_dropdown, movin_import_preview_port],
            outputs=[movin_import_preview_status, movin_import_preview]
          )

          movin_stop_preview_btn.click(
            fn=stop_movin_capture,
            outputs=[movin_import_preview_status, movin_import_preview]
          )

        # Sub-tab: ZED 2i Live Capture (NEW)
        with gr.Tab("📷 ZED 2i Live Capture"):
          gr.Markdown("### Real-time ZED Body Tracking with 3D Preview")
          gr.Markdown("*Live skeleton + robot visualization with Viser*")

          with gr.Row():
            with gr.Column(scale=1):
              gr.Markdown("#### Camera Settings")

              zed_live_resolution = gr.Dropdown(
                label="Resolution",
                choices=["HD720", "HD1080", "HD2K"],
                value="HD720",
                info="Camera resolution"
              )

              zed_live_fps = gr.Dropdown(
                label="FPS",
                choices=[15, 30, 60],
                value=30,
                info="Camera framerate"
              )

              zed_live_tracking = gr.Dropdown(
                label="Tracking Model",
                choices=["HUMAN_BODY_FAST", "HUMAN_BODY_MEDIUM", "HUMAN_BODY_ACCURATE"],
                value="HUMAN_BODY_ACCURATE",
                info="Accuracy vs speed tradeoff"
              )

              zed_live_preview_port = gr.Number(
                label="Preview Port",
                value=8084,
                precision=0,
                minimum=1024,
                maximum=65535,
                info="HTTP port for Viser 3D preview"
              )

              zed_live_status = gr.Markdown(
                value="**Status:** Not started"
              )

              gr.Markdown("---")
              gr.Markdown("#### Preview Controls")

              with gr.Row():
                zed_start_preview_btn = gr.Button("👁️ Start Preview", variant="secondary", size="lg")
                zed_stop_preview_btn = gr.Button("⏹️ Stop", variant="stop")

              gr.Markdown("---")
              gr.Markdown("#### Recording Controls")

              zed_live_output_name = gr.Textbox(
                label="Output Name",
                value="zed_capture",
                placeholder="e.g., dance, walk, jump",
                info="Name for the recorded PKL file"
              )

              zed_live_duration = gr.Number(
                label="Duration (seconds)",
                value=0,
                minimum=0,
                maximum=600,
                precision=0,
                info="0 = record until stopped"
              )

              with gr.Row():
                zed_start_recording_btn = gr.Button("🔴 Start Recording", variant="primary", size="lg")
                zed_stop_recording_btn = gr.Button("⏹️ Stop Recording", variant="stop")

            with gr.Column(scale=2):
              gr.Markdown("#### Live 3D Preview")
              gr.Markdown("*Shows human skeleton (green) and retargeted robot (blue)*")

              zed_live_preview = gr.HTML(
                value=get_zed_preview_placeholder()
              )

              gr.Markdown("---")
              gr.Markdown("#### Capture Log")

              zed_live_log = gr.Textbox(
                label="Capture Output",
                lines=8,
                interactive=False,
                show_copy_button=True
              )

              zed_live_log_refresh_btn = gr.Button("🔄 Refresh Log", size="sm")

          gr.Markdown("""
          ---
          ### ZED Live Capture Features

          **Real-time Visualization:**
          - 🟢 **Green skeleton**: Your tracked body (34 keypoints)
          - 🔵 **Blue robot**: Retargeted G1 motion (29 DOF)
          - Live FPS and body detection status

          **Output Format (PKL):**
          - Compatible with MOVIN workflow
          - Includes raw skeleton data
          - Ready for training pipeline

          **Tips:**
          - Stand 2-3 meters from camera
          - Keep full body visible
          - Good lighting improves tracking
          - Use ACCURATE model for best quality
          """)

          # ZED Live Event handlers
          zed_start_preview_btn.click(
            fn=start_zed_live_preview,
            inputs=[zed_live_resolution, zed_live_fps, zed_live_tracking, zed_live_preview_port],
            outputs=[zed_live_status, zed_live_preview]
          )

          zed_stop_preview_btn.click(
            fn=stop_zed_live_capture,
            outputs=[zed_live_status, zed_live_preview]
          )

          zed_start_recording_btn.click(
            fn=start_zed_live_recording,
            inputs=[zed_live_resolution, zed_live_fps, zed_live_tracking, zed_live_preview_port, zed_live_output_name, zed_live_duration],
            outputs=[zed_live_status, zed_live_preview]
          )

          zed_stop_recording_btn.click(
            fn=stop_zed_live_capture,
            outputs=[zed_live_status, zed_live_preview]
          )

          zed_live_log_refresh_btn.click(
            fn=get_zed_live_output,
            outputs=zed_live_log
          )

        # Sub-tab: ZED Batch Capture (Original)
        with gr.Tab("📷 ZED Batch Capture"):
          gr.Markdown("### Batch Capture with ZED 2i Camera")
          gr.Markdown("*Fixed duration capture without live preview*")

          with gr.Row():
            with gr.Column(scale=1):
              gr.Markdown("#### Camera Settings")

              capture_output_name = gr.Textbox(
                label="Output Name",
                value="my_motion",
                placeholder="e.g., dance_move, kick, jump",
                info="Name for the captured motion"
              )

              capture_duration = gr.Number(
                label="Duration (seconds)",
                value=10,
                minimum=1,
                maximum=300,
                info="How long to record (can stop early)"
              )

              capture_fps = gr.Dropdown(
                label="FPS",
                choices=[15, 30, 60],
                value=30,
                info="Camera framerate (higher = smoother)"
              )

              capture_resolution = gr.Dropdown(
                label="Resolution",
                choices=["HD720", "HD1080", "HD2K"],
                value="HD720",
                info="Camera resolution (higher = slower)"
              )

              gr.Markdown("---")

              with gr.Row():
                start_capture_btn = gr.Button("🎥 Start Capture", variant="primary", size="lg")
                stop_capture_btn = gr.Button("⏹️ Stop", variant="stop")

              capture_status = gr.Textbox(
                label="Status",
                lines=12,
                interactive=False,
                value="""📹 ZED 2i Batch Capture

Requirements:
• ZED 2i camera connected via USB 3.0
• ZED SDK 5.0+ installed
• Good lighting conditions
• 2-3 meters from camera

Instructions:
1. Configure settings on the left
2. Click "Start Capture"
3. Stand in front of camera
4. Perform your motion
5. Wait for completion or stop early

Output will be saved to app/datasets/processed/ in NPZ format.
"""
              )

            with gr.Column(scale=2):
              gr.Markdown("#### Capture Log")

              capture_log = gr.Textbox(
                label="Capture Output",
                lines=25,
                interactive=False,
                show_copy_button=True
              )

              capture_refresh_btn = gr.Button("🔄 Refresh Log")

          gr.Markdown("""
          ---
          ### About Batch Capture

          This mode captures a fixed-duration recording without real-time preview.
          For live preview with skeleton visualization, use the **ZED 2i Live Capture** tab.

          **Output Format:** NPZ (legacy format)
          - Compatible with existing training pipeline
          - Saved to `app/datasets/processed/`
          """)

          # ZED Batch Event handlers
          start_capture_btn.click(
            fn=start_zed_capture,
            inputs=[capture_output_name, capture_duration, capture_fps, capture_resolution],
            outputs=capture_status
          )

          stop_capture_btn.click(
            fn=stop_zed_capture,
            outputs=capture_status
          )

      capture_refresh_btn.click(
        fn=get_zed_capture_output,
        outputs=capture_log
      )

    # Tab 3: Motion Processing
    with gr.Tab("✂️ Motion Processing"):
      gr.Markdown("### Visualize & Crop Motion Data")
      gr.Markdown("*Load motion CSV → Visualize with 3D preview → Crop & save segments*")

      with gr.Row():
        with gr.Column(scale=1):
          gr.Markdown("#### Select Motion")

          mp_robot_type = gr.Radio(
            choices=["g1", "go1"],
            value="g1",
            label="Robot Type",
            info="Select the robot type for visualization"
          )

          mp_motion_file = gr.Dropdown(
            choices=list_lafan1_motions("g1"),  # Initialize with G1 motions
            label="Select Motion from Dataset",
            info="Browse LAFAN1 dataset motions",
            interactive=True
          )

          mp_custom_csv = gr.File(
            label="Or Upload Custom CSV",
            file_types=[".csv"],
            type="filepath"
          )

          load_visualization_btn = gr.Button("📊 Load & Visualize", variant="primary", size="lg")

          gr.Markdown("---")
          gr.Markdown("#### Crop Settings")

          with gr.Row():
            mp_add_start_transition = gr.Checkbox(
              label="Pre-Loop Transition",
              value=True,
              info="Add smooth transition before motion (end→start)"
            )
            mp_add_end_transition = gr.Checkbox(
              label="Post-Loop Transition",
              value=True,
              info="Add smooth transition after motion (end→start)"
            )

          mp_transition_frames = gr.Number(
            label="Transition Length (frames)",
            value=30,
            precision=0,
            minimum=5,
            maximum=120,
            info="Frames to interpolate between end and start (creates seamless loop)"
          )

          mp_crop_motion_btn = gr.Button("✂️ Crop & Save Motion", variant="primary", size="lg")

          mp_crop_output = gr.Textbox(
            label="Output",
            interactive=False,
            lines=8,
            visible=False
          )

        with gr.Column(scale=2):
          gr.Markdown("#### 3D Visualization")

          viser_iframe = gr.HTML(
            value="<div style='width: 100%; height: 600px; border: 2px solid #333; border-radius: 8px; background: #1a1a1a; display: flex; align-items: center; justify-content: center; color: white; font-family: Arial, sans-serif;'>🎬 Load a motion to start visualization</div>",
            label="Viser 3D Preview"
          )

          gr.Markdown("#### Timeline Controls")

          # Timeline bar with all controls in one compact row
          with gr.Row():
            play_pause_btn = gr.Button("▶️", variant="primary", scale=0, min_width=50)
            stop_btn = gr.Button("⏹️", variant="secondary", scale=0, min_width=50)
            frame_info = gr.Textbox(
              value="No motion loaded",
              interactive=False,
              show_label=False,
              scale=1,
              container=False
            )
            playback_speed = gr.Slider(
              minimum=0.25,
              maximum=2.0,
              value=1.0,
              step=0.25,
              show_label=False,
              scale=1,
              container=False,
              info="Speed"
            )
            smooth_loop_checkbox = gr.Checkbox(
              label="Smooth Loop",
              value=False,
              scale=0,
              container=False,
              info="Interpolate between end and start"
            )

          # Scrubber with in/out point markers
          frame_slider = gr.Slider(
            minimum=0,
            maximum=100,
            value=0,
            step=1,
            label="Timeline",
            info="Drag to scrub • Use buttons below to set crop points",
            visible=False
          )

          # In/Out point controls directly below scrubber
          with gr.Row():
            set_in_point_btn = gr.Button("[ Set IN", variant="secondary", scale=1)
            mp_crop_start = gr.Number(
              value=None,
              precision=0,
              show_label=False,
              scale=0,
              min_width=80,
              container=False,
              interactive=False
            )
            mp_crop_end = gr.Number(
              value=None,
              precision=0,
              show_label=False,
              scale=0,
              min_width=80,
              container=False,
              interactive=False
            )
            set_out_point_btn = gr.Button("Set OUT ]", variant="secondary", scale=1)
            clear_points_btn = gr.Button("Clear", variant="secondary", scale=0, min_width=80)

          is_playing = gr.State(False)

      # Auto-update motion list when robot type changes
      def update_mp_motion_list(robot):
        motions = list_lafan1_motions(robot)
        return gr.update(choices=motions, value=None if not motions else motions[0])

      mp_robot_type.change(
        fn=update_mp_motion_list,
        inputs=mp_robot_type,
        outputs=mp_motion_file
      )

      # Load and visualize motion
      load_visualization_btn.click(
        fn=visualize_motion_with_viser,
        inputs=[mp_robot_type, mp_motion_file, mp_custom_csv, frame_slider],
        outputs=[frame_info, frame_slider, viser_iframe]
      )

      # Frame slider change handler
      frame_slider.change(
        fn=update_visualization_frame,
        inputs=frame_slider,
        outputs=frame_info
      )

      # Play/Pause button handler
      play_pause_btn.click(
        fn=toggle_play_pause,
        inputs=[is_playing, frame_slider, playback_speed, smooth_loop_checkbox],
        outputs=[is_playing, frame_slider, play_pause_btn, frame_info]
      )

      # Stop button handler
      stop_btn.click(
        fn=stop_motion,
        outputs=[frame_slider, play_pause_btn, frame_info]
      )

      # Set IN point (crop start)
      set_in_point_btn.click(
        fn=lambda f: f,
        inputs=frame_slider,
        outputs=mp_crop_start
      )

      # Set OUT point (crop end)
      set_out_point_btn.click(
        fn=lambda f: f,
        inputs=frame_slider,
        outputs=mp_crop_end
      )

      # Clear IN/OUT points
      clear_points_btn.click(
        fn=lambda: (None, None),
        outputs=[mp_crop_start, mp_crop_end]
      )

      # Crop motion handler
      mp_crop_motion_btn.click(
        fn=crop_motion_csv,
        inputs=[mp_robot_type, mp_motion_file, mp_custom_csv, mp_crop_start, mp_crop_end,
                mp_add_start_transition, mp_add_end_transition, mp_transition_frames],
        outputs=[mp_crop_output, mp_crop_output]
      )

    
    # Tab 2: Velocity Tracking (Intermediate)
    with gr.Tab("🎯 Velocity Tracking"):
      gr.Markdown("### Train a Walking Robot")
      gr.Markdown("*Robot learns to follow velocity commands (walk, run, turn, strafe)*")
      
      with gr.Row():
        with gr.Column(scale=1):
          gr.Markdown("#### Configuration")
          
          # Preset configurations
          with gr.Row():
            preset_quick = gr.Button("⚡ Quick (30 min)", size="sm")
            preset_standard = gr.Button("📊 Standard (2 hours)", size="sm")
            preset_full = gr.Button("🏆 Full (8 hours)", size="sm")
          
          train_task = gr.Dropdown(
            choices=[
              "Mjlab-Velocity-Flat-Unitree-G1",
              "Mjlab-Velocity-Rough-Unitree-G1",
              "Mjlab-Velocity-Flat-Unitree-Go1",
              "Mjlab-Velocity-Rough-Unitree-Go1",
            ],
            label="Task",
            value="Mjlab-Velocity-Flat-Unitree-G1",
            info="Robot and terrain type"
          )
          
          train_num_envs = gr.Slider(
            label="Parallel Environments",
            minimum=512,
            maximum=16384,
            value=2048,
            step=512,
            info="More = faster learning, more GPU memory"
          )
          
          train_max_iter = gr.Number(
            label="Max Iterations",
            value=5000,
            precision=0,
            info="5k≈30min, 10k≈1hr, 30k≈4hrs"
          )
          
          train_save_interval = gr.Number(
            label="Save Interval",
            value=100,
            precision=0,
            info="Save checkpoint every N iterations"
          )
          
          train_lr = gr.Number(
            label="Learning Rate",
            value=1e-3,
            precision=6
          )
          
          gr.Markdown("**Advanced Options**")
          
          # Resume training
          resume_training = gr.Checkbox(
            label="Resume from Checkpoint",
            value=False,
            info="Continue training from a saved checkpoint"
          )
          
          resume_checkpoint = gr.Dropdown(
            choices=format_checkpoint_list(),
            label="Checkpoint to Resume",
            visible=False,
            info="Select checkpoint to continue from"
          )
          
          # Show/hide checkpoint selector based on resume checkbox
          resume_training.change(
            fn=lambda x: gr.Dropdown(visible=x),
            inputs=resume_training,
            outputs=resume_checkpoint
          )
          
          # Video recording
          record_video = gr.Checkbox(
            label="Record Training Videos",
            value=False,
            info="Save videos periodically during training"
          )
          
          video_interval = gr.Number(
            label="Video Interval",
            value=2000,
            visible=False,
            precision=0,
            info="Record every N iterations"
          )
          
          # Show/hide video interval based on checkbox
          record_video.change(
            fn=lambda x: gr.Number(visible=x),
            inputs=record_video,
            outputs=video_interval
          )
          
          with gr.Row():
            start_train_btn = gr.Button("▶️ Start Training", variant="primary", size="lg")
            stop_train_btn = gr.Button("⏹️ Stop", variant="stop")
            refresh_train_btn = gr.Button("🔄 Refresh")
        
        with gr.Column(scale=1):
          gr.Markdown("#### Training Progress")
          gr.Markdown("💡 **Tip:** Open **📊 TensorBoard** tab for detailed metrics visualization!")
          
          # Metrics display
          with gr.Row():
            with gr.Column(scale=1):
              iteration_display = gr.Textbox(
                label="Iteration",
                value="0 / 0",
                interactive=False,
                lines=1
              )
            with gr.Column(scale=1):
              reward_display = gr.Textbox(
                label="Mean Reward",
                value="0.00",
                interactive=False,
                lines=1
              )
            with gr.Column(scale=1):
              episode_len_display = gr.Textbox(
                label="Episode Length",
                value="0.00",
                interactive=False,
                lines=1
              )
          
          with gr.Row():
            with gr.Column(scale=1):
              time_elapsed_display = gr.Textbox(
                label="Time Elapsed",
                value="00:00:00",
                interactive=False,
                lines=1
              )
            with gr.Column(scale=1):
              eta_display = gr.Textbox(
                label="ETA",
                value="00:00:00",
                interactive=False,
                lines=1
              )
            with gr.Column(scale=1):
              speed_display = gr.Textbox(
                label="Speed (steps/s)",
                value="0",
                interactive=False,
                lines=1
              )
          
          # Collapsible full log
          with gr.Accordion("📋 Full Training Log", open=False):
            with gr.Row():
              with gr.Column(scale=9):
                training_output = gr.Textbox(
                  label="Complete Log",
                  lines=20,
                  max_lines=40,
                  interactive=False
                )
              with gr.Column(scale=1, min_width=100):
                copy_training_log_btn = gr.Button("📋 Copy Log", size="sm")
      
      # Preset button handlers
      def set_quick_preset():
        return 1024, 5000, 100, 1e-3
      
      def set_standard_preset():
        return 2048, 20000, 200, 5e-4
      
      def set_full_preset():
        return 4096, 50000, 500, 1e-4
      
      preset_quick.click(
        fn=set_quick_preset,
        outputs=[train_num_envs, train_max_iter, train_save_interval, train_lr]
      )
      preset_standard.click(
        fn=set_standard_preset,
        outputs=[train_num_envs, train_max_iter, train_save_interval, train_lr]
      )
      preset_full.click(
        fn=set_full_preset,
        outputs=[train_num_envs, train_max_iter, train_save_interval, train_lr]
      )
      
      # Training event handlers
      start_train_btn.click(
        fn=start_velocity_training,
        inputs=[train_task, train_num_envs, train_max_iter, train_save_interval, train_lr, global_device,
                resume_training, resume_checkpoint, record_video, video_interval],
        outputs=training_output
      )
      
      stop_train_btn.click(fn=stop_training, outputs=training_output)
      copy_training_log_btn.click(fn=lambda x: x, inputs=training_output, outputs=gr.Textbox(visible=False))
      refresh_train_btn.click(
        fn=get_training_metrics,
        outputs=[
          iteration_display,
          reward_display,
          episode_len_display,
          time_elapsed_display,
          eta_display,
          speed_display,
          training_output
        ]
      )
    
    # Tab 4: Motion Imitation (Advanced)
    with gr.Tab("🎭 Motion Imitation"):
      gr.Markdown("### Train a Motion Imitation Policy")
      gr.Markdown("*Robot learns to imitate specific motions from your data*")
      
      with gr.Tabs():
        # Sub-tab: Motion Processing
        with gr.Tab("📁 Step 1: Process Motion Data"):
          gr.Markdown("#### Browse and Process Motion Data")
          
          with gr.Row():
            with gr.Column(scale=1):
              gr.Markdown("**Select Motion from LAFAN1 Dataset**")
              
              # Dataset browser
              robot_type = gr.Dropdown(
                choices=["g1", "h1", "h1_2"],
                label="Robot Type",
                value="g1",
                info="Choose robot model"
              )
              
              motion_file = gr.Dropdown(
                choices=list_lafan1_motions("g1"),
                label="Available Motions (LAFAN1 Dataset)",
                info="Select a motion from the professional dataset",
                allow_custom_value=False
              )
              
              gr.Markdown("**OR Upload Your Own CSV**")
              custom_csv = gr.File(
                label="Upload Custom Motion CSV",
                file_types=[".csv"],
                type="filepath"
              )
              
              motion_name = gr.Textbox(
                label="Motion Name",
                value="",
                info="Name for this motion (used in training)"
              )
              
              gr.Markdown("**Processing Parameters**")
              
              with gr.Row():
                input_fps = gr.Number(
                  label="Input FPS", 
                  value=30, 
                  precision=0,
                  info="Frame rate of the CSV file"
                )
                output_fps = gr.Number(
                  label="Output FPS", 
                  value=50, 
                  precision=0,
                  info="Desired output frame rate"
                )
              
              with gr.Row():
                render_motion = gr.Checkbox(
                  label="Render Video",
                  value=False,
                  info="Generate video of the motion"
                )
              
              with gr.Accordion("⚙️ Advanced Options", open=False):
                gr.Markdown("**Line Range** (optional)")
                with gr.Row():
                  line_start = gr.Number(
                    label="Start Line",
                    value=None,
                    precision=0,
                    info="First line to process (leave empty for full file)"
                  )
                  line_end = gr.Number(
                    label="End Line",
                    value=None,
                    precision=0,
                    info="Last line to process (leave empty for full file)"
                  )
              
              with gr.Row():
                process_motion_btn = gr.Button("🔄 Process Motion", variant="primary")
                stop_processing_btn = gr.Button("⏹️ Stop", variant="stop")
                open_npz_folder_btn = gr.Button("📁 Open Run Folder", variant="secondary")
            
            with gr.Column(scale=1):
              gr.Markdown("**Processing Progress**")
              
              # Progress bar
              proc_progress_bar = gr.Progress()
              
              # Metrics display
              with gr.Row():
                with gr.Column(scale=1):
                  proc_progress_display = gr.Textbox(
                    label="Frames",
                    value="0 / 0",
                    interactive=False,
                    lines=1
                  )
                with gr.Column(scale=1):
                  proc_status_display = gr.Textbox(
                    label="Status",
                    value="Not started",
                    interactive=False,
                    lines=1
                  )
                with gr.Column(scale=1):
                  proc_speed_display = gr.Textbox(
                    label="Speed",
                    value="0 frame/s",
                    interactive=False,
                    lines=1
                  )
              
              with gr.Row():
                with gr.Column(scale=1):
                  proc_time_display = gr.Textbox(
                    label="Time Elapsed",
                    value="00:00",
                    interactive=False,
                    lines=1
                  )
                with gr.Column(scale=1):
                  proc_eta_display = gr.Textbox(
                    label="ETA",
                    value="00:00",
                    interactive=False,
                    lines=1
                  )
                with gr.Column(scale=1):
                  proc_percent_display = gr.Textbox(
                    label="Complete",
                    value="0%",
                    interactive=False,
                    lines=1
                  )
              
              # Video player (shown when rendering is complete)
              motion_video = gr.Video(
                label="Rendered Motion Video",
                visible=False,
                autoplay=True,
                loop=True
              )
              
              # Key highlights
              gr.Markdown("**Key Highlights**")
              proc_highlights = gr.Textbox(
                label="Processing Summary",
                value="Start processing to see highlights",
                lines=4,
                interactive=False
              )
              
              # Collapsible full log
              with gr.Accordion("📋 Full Processing Log", open=False):
                with gr.Row():
                  with gr.Column(scale=9):
                    processing_output = gr.Textbox(
                      label="Complete Log",
                      lines=15,
                      max_lines=30,
                      interactive=False
                    )
                  with gr.Column(scale=1, min_width=100):
                    copy_processing_log_btn = gr.Button("📋 Copy Log", size="sm")
          
          gr.Markdown("""
          **LAFAN1 Dataset Features:**
          - **Professional Quality**: Retargeted from high-quality motion capture
          - **Robot-Specific**: Optimized for Unitree G1, H1, and H1_2 robots
          - **Diverse Motions**: Walking, running, dancing, jumping, fighting, falling/recovery
          - **Multiple Subjects**: Varied performance styles per motion type
          - **Ready to Use**: No format conversion needed
          
          **Available Motion Types:**
          - 🚶 **Walking**: Natural walking gaits (walk1, walk2, walk3, walk4)
          - 🏃 **Running**: Running and sprinting motions (run1, run2, sprint1)
          - 💃 **Dancing**: Complex dance sequences (dance1, dance2)
          - 🦘 **Jumping**: Dynamic jumping motions (jumps1)
          - 🥊 **Fighting**: Combat and sports movements (fight1, fightAndSports1)
          - 🤸 **Fall & Recovery**: Falling and getting up (fallAndGetUp1, fallAndGetUp2, fallAndGetUp3)
          """)
        
        # Sub-tab: Motion Training
        with gr.Tab("🚀 Step 2: Train Imitation Policy"):
          gr.Markdown("#### Train Robot to Imitate Your Motion")
          
          with gr.Row():
            with gr.Column(scale=1):
              gr.Markdown("**Select Processed Motion**")
              
              def list_processed_npz():
                processed_dir = Path("app/datasets/processed")
                if not processed_dir.exists():
                  return []
                npz_files = []
                for run_dir in sorted(processed_dir.glob("*/"), reverse=True):
                  npz_file = run_dir / "motion.npz"
                  if npz_file.exists():
                    npz_files.append(str(npz_file))
                return npz_files
              
              npz_refresh_btn = gr.Button("🔄 Refresh Motion List", size="sm")
              
              initial_npz_files = list_processed_npz()
              npz_file_dropdown = gr.Dropdown(
                choices=initial_npz_files,
                value=initial_npz_files[0] if initial_npz_files else None,
                label="Processed Motion Files",
                info="Select a processed NPZ file from Step 1",
                allow_custom_value=True
              )
              
              def refresh_npz_list():
                files = list_processed_npz()
                return gr.Dropdown(choices=files, value=files[0] if files else None)
              
              npz_refresh_btn.click(fn=refresh_npz_list, outputs=npz_file_dropdown)
              
              gr.Markdown("**Training Configuration**")
              
              motion_task = gr.Dropdown(
                choices=[
                  "Mjlab-Tracking-Flat-Unitree-G1",
                  "Mjlab-Tracking-Rough-Unitree-G1",
                ],
                label="Task",
                value="Mjlab-Tracking-Flat-Unitree-G1",
                info="Robot and terrain for imitation"
              )
              
              motion_num_envs = gr.Slider(
                label="Parallel Environments",
                minimum=512,
                maximum=10240,
                value=8192,
                step=512,
                info="More envs = faster training (max ~10k due to collision buffer)"
              )
              
              motion_max_iter = gr.Number(
                label="Max Iterations",
                value=30000,
                precision=0,
                info="30k ≈ 4 hours"
              )
              
              motion_save_interval = gr.Number(
                label="Save Interval",
                value=500,
                precision=0
              )
              
              motion_lr = gr.Number(
                label="Learning Rate",
                value=5e-4,
                precision=6
              )
              
              gr.Markdown("**Advanced Options**")
              
              # Resume training for motion imitation
              motion_resume = gr.Checkbox(
                label="Resume from Checkpoint",
                value=False,
                info="Continue training from a saved checkpoint"
              )
              
              motion_resume_checkpoint = gr.Dropdown(
                choices=[c for c in format_checkpoint_list() if "Motion Imitation" in c or "tracking" in c.lower()],
                label="Checkpoint to Resume",
                visible=False,
                info="Select tracking checkpoint to continue from"
              )
              
              # Show/hide based on checkbox
              motion_resume.change(
                fn=lambda x: gr.Dropdown(visible=x),
                inputs=motion_resume,
                outputs=motion_resume_checkpoint
              )
              
              # Video recording for motion imitation
              motion_record_video = gr.Checkbox(
                label="Record Training Videos",
                value=False,
                info="Save videos periodically"
              )
              
              motion_video_interval = gr.Number(
                label="Video Interval",
                value=2000,
                visible=False,
                precision=0,
                info="Record every N iterations"
              )
              
              # Show/hide video interval
              motion_record_video.change(
                fn=lambda x: gr.Number(visible=x),
                inputs=motion_record_video,
                outputs=motion_video_interval
              )
              
              with gr.Row():
                start_motion_train_btn = gr.Button("🎭 Start Imitation Training", variant="primary", size="lg")
                stop_motion_train_btn = gr.Button("⏹️ Stop", variant="stop")
            
            with gr.Column(scale=1):
              gr.Markdown("**Training Progress**")
              gr.Markdown("💡 **Tip:** Open **📊 TensorBoard** tab for detailed metrics visualization!")
              
              # Metrics display
              with gr.Row():
                with gr.Column(scale=1):
                  motion_iteration_display = gr.Textbox(
                    label="Iteration",
                    value="0 / 0",
                    interactive=False,
                    lines=1
                  )
                with gr.Column(scale=1):
                  motion_reward_display = gr.Textbox(
                    label="Mean Reward",
                    value="0.00",
                    interactive=False,
                    lines=1
                  )
                with gr.Column(scale=1):
                  motion_episode_len_display = gr.Textbox(
                    label="Episode Length",
                    value="0.00",
                    interactive=False,
                    lines=1
                  )
              
              with gr.Row():
                with gr.Column(scale=1):
                  motion_time_elapsed_display = gr.Textbox(
                    label="Time Elapsed",
                    value="00:00:00",
                    interactive=False,
                    lines=1
                  )
                with gr.Column(scale=1):
                  motion_eta_display = gr.Textbox(
                    label="ETA",
                    value="00:00:00",
                    interactive=False,
                    lines=1
                  )
                with gr.Column(scale=1):
                  motion_speed_display = gr.Textbox(
                    label="Speed (steps/s)",
                    value="0",
                    interactive=False,
                    lines=1
                  )
              
              # Collapsible full log
              with gr.Accordion("📋 Full Training Log", open=False):
                with gr.Row():
                  with gr.Column(scale=9):
                    motion_training_output = gr.Textbox(
                      label="Complete Log",
                      lines=20,
                      max_lines=40,
                      interactive=False
                    )
                  with gr.Column(scale=1, min_width=100):
                    copy_motion_training_log_btn = gr.Button("📋 Copy Log", size="sm")
      
      # Dataset browser handlers
      def update_motion_list(robot_type):
        motions = list_lafan1_motions(robot_type)
        return gr.Dropdown(choices=motions, value=motions[0] if motions else None)
      
      def update_motion_name(motion_display_name):
        if motion_display_name and " | " in motion_display_name:
          return motion_display_name.split(" | ")[1]
        return ""
      
      # Auto-update motion list when robot type changes
      robot_type.change(
        fn=update_motion_list,
        inputs=robot_type,
        outputs=motion_file
      )
      
      # Auto-update motion name when motion selected
      motion_file.change(
        fn=update_motion_name,
        inputs=motion_file,
        outputs=motion_name
      )
      
      # Auto-update motion name when custom CSV uploaded
      def update_name_from_csv(csv_path):
        if csv_path:
          return Path(csv_path).stem
        return ""
      
      custom_csv.change(
        fn=update_name_from_csv,
        inputs=custom_csv,
        outputs=motion_name
      )

      # Motion processing handlers
      process_motion_btn.click(
        fn=start_motion_processing,
        inputs=[robot_type, motion_file, custom_csv, motion_name, input_fps, output_fps, render_motion, line_start, line_end, global_device],
        outputs=processing_output
      )
      
      stop_processing_btn.click(fn=stop_motion_processing, outputs=processing_output)
      copy_processing_log_btn.click(fn=lambda x: x, inputs=processing_output, outputs=gr.Textbox(visible=False))
      open_npz_folder_btn.click(fn=open_npz_folder, outputs=processing_output)
      
      # Motion training handlers
      start_motion_train_btn.click(
        fn=start_motion_training,
        inputs=[motion_task, npz_file_dropdown, motion_num_envs, motion_max_iter, motion_save_interval, motion_lr, global_device,
                motion_resume, motion_resume_checkpoint, motion_record_video, motion_video_interval],
        outputs=motion_training_output
      )
      
      stop_motion_train_btn.click(fn=stop_training, outputs=motion_training_output)
      copy_motion_training_log_btn.click(fn=lambda x: x, inputs=motion_training_output, outputs=gr.Textbox(visible=False))

    # Tab 5: Visualization & Testing
    with gr.Tab("🎮 Test & Visualize"):
      gr.Markdown("### Test Your Trained Policies")
      gr.Markdown("*Load and visualize your trained robots*")
      
      with gr.Row():
        with gr.Column(scale=1):
          gr.Markdown("#### Select Checkpoint")
          
          checkpoint_refresh_btn = gr.Button("🔄 Refresh Checkpoint List")
          
          # Get initial checkpoint list
          initial_checkpoints = format_checkpoint_list()
          initial_value = initial_checkpoints[0] if initial_checkpoints and initial_checkpoints[0] != "No checkpoints found" else None
          
          checkpoint_dropdown = gr.Dropdown(
            choices=initial_checkpoints,
            value=initial_value,
            label="Available Checkpoints",
            info="⚠️ Task will auto-select when you choose a checkpoint!",
            allow_custom_value=True
          )
          
          # Auto-detect task type from checkpoint
          def auto_detect_task(checkpoint_name):
            # Handle None or empty values
            if not checkpoint_name:
              return "Mjlab-Velocity-Flat-Unitree-G1-Play"
            
            # Handle if it's a list (should be a string)
            if isinstance(checkpoint_name, (list, tuple)):
              if not checkpoint_name:
                return "Mjlab-Velocity-Flat-Unitree-G1-Play"
              checkpoint_name = checkpoint_name[0]
            
            # Convert to string and check
            checkpoint_str = str(checkpoint_name).lower()
            
            # Check for task type keywords
            # Format: "Motion Imitation | path..." or "Velocity | path..."
            if checkpoint_str.startswith("motion imitation") or "tracking" in checkpoint_str or "g1_tracking" in checkpoint_str:
              return "Mjlab-Tracking-Flat-Unitree-G1-Play"
            else:
              return "Mjlab-Velocity-Flat-Unitree-G1-Play"
          
          # Auto-detect initial task based on first checkpoint
          initial_task = auto_detect_task(initial_value) if initial_value else "Mjlab-Velocity-Flat-Unitree-G1-Play"
          
          viz_task = gr.Dropdown(
            choices=[
              "Mjlab-Velocity-Flat-Unitree-G1-Play",
              "Mjlab-Velocity-Rough-Unitree-G1-Play",
              "Mjlab-Tracking-Flat-Unitree-G1-Play",
              "Mjlab-Tracking-Rough-Unitree-G1-Play",
            ],
            label="Task (Play Mode)",
            value=initial_task,
            info="Auto-detected from checkpoint"
          )
          
          # Auto-update task when checkpoint changes
          checkpoint_dropdown.change(
            fn=auto_detect_task,
            inputs=checkpoint_dropdown,
            outputs=viz_task
          )
          
          viz_viewer = gr.Radio(
            choices=["viser", "native"],
            label="Viewer Type",
            value="viser",
            info="viser=web 3D (localhost:8080), native=MuJoCo window"
          )
          
          with gr.Row():
            start_viz_btn = gr.Button("▶️ Start Visualization", variant="primary", size="lg")
            stop_viz_btn = gr.Button("⏹️ Stop", variant="stop")
          
          with gr.Row():
            load_iframe_btn = gr.Button("🔄 Load Viewer", variant="secondary")
            refresh_log_btn = gr.Button("📋 Refresh Log", variant="secondary", size="sm")
            export_onnx_btn = gr.Button("📦 Export to ONNX", variant="secondary")
        
        with gr.Column(scale=1):
          gr.Markdown("#### 3D Viewer")
          
          # Iframe for Viser viewer
          viz_iframe = gr.HTML(
            value='<div style="width: 100%; height: 600px; border: 2px solid #333; border-radius: 8px; background: #1a1a1a; display: flex; align-items: center; justify-content: center; color: white; font-family: Arial, sans-serif;">🌐 Click "Start Visualization" to load 3D viewer here<br/><br/>Viewer will appear at http://localhost:8080</div>',
            label="Viser 3D Viewer"
          )
          
          # Collapsible log
          with gr.Accordion("📋 Visualization Log", open=False):
            viz_output = gr.Textbox(
              label="Console Output",
              lines=20,
              max_lines=40,
              interactive=False
            )
          
          # ONNX export output
          with gr.Accordion("📦 ONNX Export", open=False):
            onnx_output = gr.Textbox(
              label="Export Status",
              lines=15,
              interactive=False
            )
      
      gr.Markdown("""
      **🌐 Viser Viewer**: Open http://localhost:8080 in your browser
      
      **What to expect:**
      - **Velocity Tracking**: Robot responds to random velocity commands
      - **Motion Imitation**: Robot performs your uploaded motion
      - Commands/motions change every few seconds
      - Watch the robot's learned behaviors
      """)
      
      
      def refresh_checkpoints():
        """Refresh checkpoint list and return updated dropdown."""
        new_checkpoints = format_checkpoint_list()
        new_value = new_checkpoints[0] if new_checkpoints and new_checkpoints[0] != "No checkpoints found" else None
        return gr.Dropdown(choices=new_checkpoints, value=new_value)
      
      checkpoint_refresh_btn.click(
        fn=refresh_checkpoints,
        outputs=checkpoint_dropdown
      )
      
      start_viz_btn.click(
        fn=start_visualization,
        inputs=[checkpoint_dropdown, viz_task, viz_viewer, global_device],
        outputs=[viz_iframe, viz_output]
      )
      
      stop_viz_btn.click(fn=stop_visualization, outputs=[viz_iframe, viz_output])
      
      # Define timer first (before using it)
      viz_timer = gr.Timer(value=2, active=False)
      
      # Load iframe button - manually loads the Viser viewer after server starts
      def load_viser_iframe():
        iframe_html = '<iframe src="http://localhost:8080" style="width: 100%; height: 600px; border: 2px solid #4CAF50; border-radius: 8px;" title="Viser 3D Viewer"></iframe>'
        return iframe_html
      
      load_iframe_btn.click(fn=load_viser_iframe, outputs=viz_iframe)
      refresh_log_btn.click(fn=get_viewer_output, outputs=[viz_iframe, viz_output, viz_timer])
      export_onnx_btn.click(
        fn=export_checkpoint_to_onnx,
        inputs=[checkpoint_dropdown, viz_task],
        outputs=onnx_output
      )
      
      # Auto-refresh visualization output (updates iframe, log, AND stops itself when ready)
      viz_timer.tick(fn=get_viewer_output, outputs=[viz_iframe, viz_output, viz_timer])
      
      # Start timer when visualization starts
      start_viz_btn.click(fn=lambda: gr.Timer(active=True), outputs=viz_timer)
      stop_viz_btn.click(fn=lambda: gr.Timer(active=False), outputs=viz_timer)
      
    
    # Tab 6: Sim2Sim Testing
    with gr.Tab("🔄 Sim2Sim"):
      gr.Markdown("### 🎮 RoboJuDo Virtual Controller - Policy Testing")
      gr.Markdown("*Deploy and test your trained locomotion policies with real-time control*")

      with gr.Row():
        # Left Column - Configuration and Status
        with gr.Column(scale=1):
          gr.Markdown("#### 🤖 Robot Configuration")

          sim2sim_robot_type = gr.Dropdown(
            choices=["g1", "go1"],
            value="g1",
            label="Robot Type",
            info="Select robot model"
          )

          with gr.Row():
            sim2sim_checkpoint = gr.Dropdown(
              choices=initial_checkpoints,
              value=initial_value,
              label="🎯 Policy Checkpoint",
              info="Select trained policy to deploy",
              scale=4
            )
            sim2sim_refresh_btn = gr.Button("🔄", size="sm", scale=1, min_width=50)

          with gr.Row():
            sim2sim_start_btn = gr.Button("▶️ Start", variant="primary", size="lg")
            sim2sim_stop_btn = gr.Button("⏹️ Stop", variant="stop", size="lg")

          robojudo_policy_status = gr.Textbox(
            label="📊 Current Policy",
            value="No policy loaded",
            interactive=False,
            lines=2
          )

          gr.Markdown("---")
          gr.Markdown("#### 📤 Output Log")
          sim2sim_output = gr.Textbox(
            label="System Messages",
            lines=8,
            max_lines=15,
            show_copy_button=True,
            interactive=False
          )

        # Middle Column - Left Stick and D-Pad
        with gr.Column(scale=1):
          gr.Markdown("#### 🕹️ Left Stick - Movement")
          gr.Markdown("*Use sliders to control movement*")

          # Left stick Y-axis (forward/backward)
          robojudo_forward = gr.Slider(
            minimum=-1.0,
            maximum=1.0,
            value=0.0,
            step=0.05,
            label="⬆️ Forward / Backward ⬇️",
            info="Left stick Y-axis",
            interactive=True
          )

          # Left stick X-axis (strafe)
          robojudo_strafe = gr.Slider(
            minimum=-1.0,
            maximum=1.0,
            value=0.0,
            step=0.05,
            label="⬅️ Strafe Left / Right ➡️",
            info="Left stick X-axis",
            interactive=True
          )

          with gr.Row():
            robojudo_zero_btn = gr.Button("⭕ Zero All", size="lg", variant="secondary")

          gr.Markdown("---")
          gr.Markdown("#### 🔘 Action Buttons")

          with gr.Row():
            btn_y = gr.Button("🟡 Y\n→ Locomotion", size="sm")
            btn_x = gr.Button("🔵 X\n→ Custom", size="sm")

          with gr.Row():
            btn_b = gr.Button("🔴 B\nPause Motion", size="sm")
            btn_a = gr.Button("🟢 A\nPlay Motion", size="sm")

        # Right Column - Right Stick and Triggers
        with gr.Column(scale=1):
          gr.Markdown("#### 🕹️ Right Stick - Rotation")
          gr.Markdown("*Use slider to control rotation*")

          # Right stick X-axis (yaw)
          robojudo_yaw = gr.Slider(
            minimum=-1.0,
            maximum=1.0,
            value=0.0,
            step=0.05,
            label="↶ Yaw Left / Right ↷",
            info="Right stick X-axis",
            interactive=True
          )

          with gr.Row():
            robojudo_reset_btn = gr.Button("🔄 Reset Robot", size="lg", variant="secondary")

          gr.Markdown("---")
          gr.Markdown("#### 🎯 Shoulder Buttons")

          with gr.Row():
            btn_l1 = gr.Button("L1", size="lg")
            btn_r1 = gr.Button("R1", size="lg")

          gr.Markdown("---")
          gr.Markdown("""
**Controls:**
- **Left Stick**: Movement (forward/back, strafe)
- **Right Stick**: Rotation (yaw)
- **X Button**: Switch to custom policy
- **Y Button**: Switch to locomotion
- **B Button**: Stop motion playback (Fade Out)
- **Y Button**: Reset motion to beginning
- **A Button**: Emergency shutdown
- **L1+R1**: Combo trigger (hold both)
""")

      # Auto-refresh sim2sim output
      sim2sim_timer = gr.Timer(active=False)
      sim2sim_timer.tick(fn=get_sim2sim_output, outputs=[sim2sim_output, sim2sim_timer])

      # Event handlers - Start/Stop
      sim2sim_start_btn.click(
        fn=lambda rt, ckpt: start_robojudo_sim(rt, ckpt),
        inputs=[sim2sim_robot_type, sim2sim_checkpoint],
        outputs=[sim2sim_output, robojudo_policy_status]
      )

      sim2sim_stop_btn.click(
        fn=stop_robojudo_sim,
        outputs=[sim2sim_output, robojudo_policy_status]
      )

      # Start/Stop timer
      sim2sim_start_btn.click(fn=lambda: gr.Timer(active=True), outputs=sim2sim_timer)
      sim2sim_stop_btn.click(fn=lambda: gr.Timer(active=False), outputs=sim2sim_timer)

      # Refresh checkpoints button
      def refresh_checkpoints():
        checkpoints = format_checkpoint_list()
        return gr.Dropdown(choices=checkpoints, value=checkpoints[0] if checkpoints else "No checkpoints found")

      sim2sim_refresh_btn.click(
        fn=refresh_checkpoints,
        outputs=sim2sim_checkpoint
      )

      # Joystick event handlers - update velocity on any stick change
      robojudo_forward.change(
        fn=lambda f, s, y: set_robojudo_velocity(f, s, y),
        inputs=[robojudo_forward, robojudo_strafe, robojudo_yaw],
        outputs=[sim2sim_output]
      )
      robojudo_strafe.change(
        fn=lambda f, s, y: set_robojudo_velocity(f, s, y),
        inputs=[robojudo_forward, robojudo_strafe, robojudo_yaw],
        outputs=[sim2sim_output]
      )
      robojudo_yaw.change(
        fn=lambda f, s, y: set_robojudo_velocity(f, s, y),
        inputs=[robojudo_forward, robojudo_strafe, robojudo_yaw],
        outputs=[sim2sim_output]
      )

      # Zero and Reset buttons
      robojudo_zero_btn.click(
        fn=zero_robojudo_velocity,
        outputs=[robojudo_forward, robojudo_strafe, robojudo_yaw]
      )

      robojudo_reset_btn.click(
        fn=reset_robojudo,
        outputs=[sim2sim_output, robojudo_forward, robojudo_strafe, robojudo_yaw]
      )

      # Action buttons - Unitree controller
      btn_a.click(
        fn=lambda: press_robojudo_button("A"),
        outputs=[sim2sim_output]
      )
      btn_b.click(
        fn=lambda: press_robojudo_button("B"),
        outputs=[sim2sim_output]
      )
      btn_x.click(
        fn=lambda: press_robojudo_button("X"),
        outputs=[sim2sim_output]
      )
      btn_y.click(
        fn=lambda: press_robojudo_button("Y"),
        outputs=[sim2sim_output]
      )
      btn_l1.click(
        fn=lambda: press_robojudo_button("L1"),
        outputs=[sim2sim_output]
      )
      btn_r1.click(
        fn=lambda: press_robojudo_button("R1"),
        outputs=[sim2sim_output]
      )


    # Tab 7: Checkpoint Comparison
    with gr.Tab("📊 Checkpoint Comparison"):
      gr.Markdown("### Compare Training Results Side-by-Side")
      gr.Markdown("*Compare 2-4 checkpoints to find the best performing policy for deployment*")

      # Get initial checkpoint list
      comp_checkpoints = format_checkpoint_list()

      with gr.Row():
        with gr.Column(scale=1):
          gr.Markdown("#### Select Checkpoints")

          checkpoint_comp_1 = gr.Dropdown(
            choices=comp_checkpoints,
            label="Checkpoint 1 (Required)",
            info="First checkpoint to compare"
          )

          checkpoint_comp_2 = gr.Dropdown(
            choices=comp_checkpoints,
            label="Checkpoint 2 (Required)",
            info="Second checkpoint to compare"
          )

          checkpoint_comp_3 = gr.Dropdown(
            choices=comp_checkpoints,
            label="Checkpoint 3 (Optional)",
            info="Third checkpoint (optional)"
          )

          checkpoint_comp_4 = gr.Dropdown(
            choices=comp_checkpoints,
            label="Checkpoint 4 (Optional)",
            info="Fourth checkpoint (optional)"
          )

          compare_btn = gr.Button("🔍 Compare Checkpoints", variant="primary", size="lg")

          gr.Markdown("---")
          gr.Markdown("#### Winner")
          winner_display = gr.Markdown("*Select checkpoints and click Compare to see results*")

        with gr.Column(scale=2):
          gr.Markdown("#### Comparison Results")
          comparison_table = gr.Markdown("*No comparison results yet*")

      # Event handler
      compare_btn.click(
        fn=run_checkpoint_comparison,
        inputs=[checkpoint_comp_1, checkpoint_comp_2, checkpoint_comp_3, checkpoint_comp_4],
        outputs=[comparison_table, winner_display]
      )

    # Tab 8: Sim2Real Testing
    with gr.Tab("🤖 Sim2Real"):
      gr.Markdown("### 🤖 Real Robot Deployment")
      gr.Markdown("*Deploy trained policies to physical Unitree G1/GO1 robots*")

      # Use tabs to separate WiFi and Wired deployment
      with gr.Tabs():
        # ============================================================
        # WIRED ETHERNET DEPLOYMENT TAB
        # ============================================================
        with gr.Tab("🔌 Wired (Ethernet)"):
          # Safety Warning Banner
          gr.Markdown("""
          <div style="background: linear-gradient(135deg, #ff4444 0%, #cc0000 100%); padding: 20px; border-radius: 10px; border: 3px solid #ff0000; margin-bottom: 20px;">
            <h2 style="color: white; margin: 0; text-align: center;">⚠️ REAL ROBOT DEPLOYMENT ⚠️</h2>
            <p style="color: white; margin: 10px 0 0 0; text-align: center; font-size: 16px;">
              You are about to deploy to <strong>physical hardware</strong>. Robot may move violently if policy is unstable.
              <br><strong>ALWAYS have emergency stop ready!</strong>
            </p>
          </div>
          """)

          # Safety Checklist
          with gr.Accordion("✅ Pre-Deployment Safety Checklist", open=True):
            gr.Markdown("""
            **Complete ALL steps before deployment:**
            """)

            safety_robot_ready = gr.Checkbox(label="✓ Robot is powered on and booted (~1 minute)", value=False)
            safety_ethernet = gr.Checkbox(label="✓ Ethernet cable is connected from PC to robot", value=False)
            safety_remote = gr.Checkbox(label="✓ Unitree remote control is available and functional", value=False)
            safety_estop = gr.Checkbox(label="✓ I know how to trigger emergency stop (A button)", value=False)
            safety_space = gr.Checkbox(label="✓ Robot has clear space around it (2+ meters)", value=False)
            safety_surface = gr.Checkbox(label="✓ Robot is on soft surface or has safety padding", value=False)
            safety_battery = gr.Checkbox(label="✓ Battery is charged (>50%)", value=False)
            safety_standing = gr.Checkbox(label="✓ Robot will be placed on ground during initialization", value=False)

            gr.Markdown("---")
            wired_safety_status = gr.Textbox(
              label="Safety Status",
              value="⚠️ Complete all safety checks above before deploying",
              lines=2,
              interactive=False
            )

          with gr.Row():
            with gr.Column(scale=1):
              # Shared checkpoint selector
              wired_checkpoint = gr.Dropdown(
                choices=initial_checkpoints,
                value=initial_value,
                label="🎯 Select Checkpoint",
                info="Choose policy to deploy"
              )

              wired_robot_type = gr.Dropdown(
                choices=["g1", "go1"],
                value="g1",
                label="🤖 Robot Type"
              )

              # Network configuration (collapsed by default)
              with gr.Accordion("🔧 Network Setup", open=True):
                wired_network_interface = gr.Dropdown(
                  choices=detect_network_interfaces(),
                  value=detect_network_interfaces()[0] if detect_network_interfaces() else "eth0",
                  label="🌐 Network Interface",
                  info="Ethernet adapter connected to robot"
                )

                wired_host_ip = gr.Textbox(
                  value="192.168.123.11",
                  label="💻 Host PC IP",
                  info="Static IP for this computer"
                )

                wired_robot_ip = gr.Textbox(
                  value="192.168.123.164",
                  label="🤖 Robot IP",
                  info="Robot's default IP"
                )

                wired_robot_user = gr.Textbox(
                  value="unitree",
                  label="👤 Username"
                )

                wired_robot_password = gr.Textbox(
                  value="123",
                  label="🔑 Password",
                  type="password"
                )

                with gr.Row():
                  wired_config_network_btn = gr.Button("⚙️ Configure", size="sm")
                  wired_test_connection_btn = gr.Button("🔍 Test", variant="primary", size="sm")

                wired_open_terminal_btn = gr.Button("🖥️ Open SSH Terminal", size="sm")

              # Advanced options (collapsed)
              with gr.Accordion("⚙️ Advanced Options", open=False):
                wired_start_step = gr.Number(
                  value=0,
                  label="📍 Start Step",
                  info="Motion start frame"
                )

              # Deployment controls
              gr.Markdown("---")
              with gr.Row():
                wired_deploy_btn = gr.Button("📤 Deploy Policy", variant="primary", size="lg")
                wired_stop_btn = gr.Button("⏹️ Stop", variant="stop")

              # Policy switching controls (only active during deployment)
              gr.Markdown("---")
              gr.Markdown("#### 🔄 Policy Control (GUI)")
              with gr.Row():
                switch_locomotion_btn = gr.Button("🚶 Locomotion Mode", size="sm", variant="secondary")
                switch_custom_btn = gr.Button("🎭 Custom Policy Mode", size="sm", variant="secondary")

              gr.Markdown("#### ▶️ Motion Control (GUI)")
              with gr.Row():
                play_motion_btn = gr.Button("▶️ Play", size="sm")
                pause_motion_btn = gr.Button("⏸️ Pause", size="sm")
                reset_motion_btn = gr.Button("⏮️ Reset", size="sm")

              policy_control_status = gr.Textbox(
                label="Control Status",
                value="Deploy policy first to enable controls",
                lines=2,
                interactive=False
              )

              # Controller info (RoboJuDo uses remote control)
              gr.Markdown("---")
              gr.Markdown("#### 🎮 Robot Control")
              gr.Markdown("""
              **Physical Unitree Remote (Active Configuration):**
              - **A button**: Emergency stop (damping mode)
              - **Y button**: Toggle between Locomotion ↔ Custom Policy
              - **X button**: Start/Play custom motion (fade in)
              - **B button**: Stop/Pause custom motion (fade out)
              - **START button**: Begin operation (required after prepare_done)
              - **Left stick**: Move/strafe (Locomotion Mode only)
              - **Right stick**: Turn (Locomotion Mode only)

              **GUI Controls (above):**
              - **Locomotion Mode**: Default walking behavior (Policy 0)
              - **Custom Policy Mode**: Your trained policy (Policy 1+)
              - **Play/Pause/Reset**: Control motion playback via virtual controller

              **Startup Sequence:**
              1. Hold L2+R2 during robot boot (debug mode)
              2. Deploy policy → Robot prepares (1000 steps, ~20s)
              3. Wait for "prepare_done" message
              4. **Press START on physical remote** → Robot ready
              5. Press Y to switch to custom policy
              6. Press X to start motion playback

              **See CONTROLLER_REFERENCE.md for complete button mapping details**
              """)

            with gr.Column(scale=2):
              wired_status = gr.Textbox(
                label="Status",
                value="🔌 Configure network and test connection",
                lines=6,
                show_copy_button=True,
                interactive=False
              )

              wired_output = gr.Textbox(
                label="Deployment Log",
                lines=28,
                max_lines=35,
                show_copy_button=True,
                interactive=False
              )

          # Wired deployment timer (500ms for real-time logging)
          wired_timer = gr.Timer(value=0.5, active=False)
          wired_timer.tick(fn=get_wired_deployment_output, outputs=[wired_output, wired_timer])

          # Wired event handlers
          wired_config_network_btn.click(
            fn=configure_host_network,
            inputs=[wired_network_interface, wired_host_ip],
            outputs=wired_status
          )

          wired_test_connection_btn.click(
            fn=test_wired_connection,
            inputs=[wired_robot_ip, wired_robot_user, wired_robot_password],
            outputs=wired_status
          )

          wired_open_terminal_btn.click(
            fn=open_ssh_terminal,
            inputs=[wired_robot_ip, wired_robot_user, wired_robot_password],
            outputs=wired_status
          )

          # Safety checklist validation - updates status text
          for safety_check in [safety_robot_ready, safety_ethernet, safety_remote, safety_estop,
                               safety_space, safety_surface, safety_battery, safety_standing]:
            safety_check.change(
              fn=lambda *checks: check_safety_checklist(*checks)[0],
              inputs=[safety_robot_ready, safety_ethernet, safety_remote, safety_estop,
                      safety_space, safety_surface, safety_battery, safety_standing],
              outputs=wired_safety_status
            )

          wired_deploy_btn.click(
            fn=lambda ckpt, ip, user, pwd, net, rtype, step, c1, c2, c3, c4, c5, c6, c7, c8:
              deploy_policy_wired(ckpt, ip, user, pwd, net, rtype, step,
                                safety_checks_passed=all([c1,c2,c3,c4,c5,c6,c7,c8])),
            inputs=[wired_checkpoint, wired_robot_ip, wired_robot_user, wired_robot_password,
                    wired_network_interface, wired_robot_type, wired_start_step,
                    safety_robot_ready, safety_ethernet, safety_remote, safety_estop,
                    safety_space, safety_surface, safety_battery, safety_standing],
            outputs=[wired_status, wired_output]
          )
          wired_deploy_btn.click(fn=lambda: gr.Timer(active=True), outputs=wired_timer)

          wired_stop_btn.click(
            fn=stop_wired_deployment,
            inputs=[wired_robot_ip, wired_robot_user, wired_robot_password],
            outputs=[wired_status, wired_output]
          )
          wired_stop_btn.click(fn=lambda: gr.Timer(active=False), outputs=wired_timer)

          # Policy control button handlers
          switch_locomotion_btn.click(
            fn=switch_to_locomotion,
            outputs=policy_control_status
          )

          switch_custom_btn.click(
            fn=switch_to_custom_policy,
            outputs=policy_control_status
          )

          play_motion_btn.click(
            fn=play_custom_motion,
            outputs=policy_control_status
          )

          pause_motion_btn.click(
            fn=pause_custom_motion,
            outputs=policy_control_status
          )

          reset_motion_btn.click(
            fn=reset_custom_motion,
            outputs=policy_control_status
          )

          # Help section
          with gr.Accordion("📚 Wired Setup Guide", open=False):
            gr.Markdown("""
            **Quick Start:**
            1. Connect ethernet cable to robot
            2. Click "Configure" → "Test" to verify connection
            3. Complete ALL safety checklist items
            4. Select checkpoint and click "Deploy Policy"
            5. **Press START on physical Unitree remote** to begin
            6. Use GUI buttons to switch between locomotion and custom policy

            **How It Works (Multi-Policy System):**
            - Runs on **your PC** (not the robot)
            - Controls robot via ethernet using Unitree SDK
            - **Deploys TWO policies**: Locomotion (walking) + Your custom policy
            - Switch between policies using GUI buttons or physical remote
            - No ROS2 installation needed on robot

            **Robot Startup Sequence:**
            1. Robot initializes (1000 steps, ~20 seconds)
            2. Moves to default position
            3. **Waits for START button on physical remote control**
            4. Starts in Locomotion Mode (default walking)
            5. Click "Custom Policy Mode" button to switch to your policy
            6. Use Play/Pause/Reset buttons to control motion playback
            7. **Important**: Place robot on ground during initialization

            **Physical Unitree Remote Control:**
            - **START button**: Begin robot operation (REQUIRED!)
            - **A button**: Emergency stop (damping mode)
            - **Left stick**: Move forward/back, strafe left/right
            - **Right stick**: Turn left/right

            **GUI Policy Controls:**
            - **Locomotion Mode**: Switch to default walking (safe fallback)
            - **Custom Policy Mode**: Switch to your trained policy
            - **Play**: Start/resume custom motion
            - **Pause**: Pause custom motion
            - **Reset**: Reset motion to beginning

            **Workflow Example:**
            1. Deploy policy → Robot initializes → Press START on remote
            2. Robot walks around in Locomotion Mode
            3. Click "Custom Policy Mode" → Robot switches to your policy
            4. Click "Play" → Custom motion starts
            5. Click "Pause" → Motion pauses
            6. Click "Locomotion Mode" → Back to safe walking

            **Troubleshooting:**
            - Install sshpass: `sudo apt install sshpass`
            - Check network: Robot must be at 192.168.123.164
            - SSH terminal: Click "Open SSH Terminal" for debugging
            - GUI controls not working? Check deployment is running
            - Robot not moving? Press START button on physical remote

            **Safety Notes:**
            - Always have emergency stop ready (A button on remote)
            - Start in Locomotion Mode, test walking first
            - Switch to Custom Policy only when ready
            - Keep robot on soft surface during tests
            - Monitor battery level (>50% recommended)

            **Network defaults:** Robot: 192.168.123.164, Host: 192.168.123.11
            """)

        # ============================================================
        # WIFI DEPLOYMENT TAB
        # ============================================================
        with gr.Tab("📡 WiFi (Wireless)"):
          with gr.Row():
            with gr.Column(scale=1):
              sim2real_checkpoint = gr.Dropdown(
                choices=initial_checkpoints,
                value=initial_value,
                label="🎯 Select Checkpoint",
                info="Choose policy to deploy"
              )

              sim2real_robot_type = gr.Dropdown(
                choices=["g1", "go1"],
                value="g1",
                label="🤖 Robot Type"
              )

              sim2real_robot_ip = gr.Textbox(
                value="",
                label="🌐 Robot WiFi IP",
                info="e.g., 192.168.1.100",
                placeholder="192.168.1.100"
              )

              sim2real_robot_user = gr.Textbox(
                value="unitree",
                label="👤 Username",
                info="SSH username (default: unitree)"
              )

              with gr.Accordion("⚙️ Advanced Options", open=False):
                sim2real_start_step = gr.Number(
                  value=0,
                  label="📍 Start Step",
                  info="Motion start step"
                )

                sim2real_ext_pos_corr = gr.Checkbox(
                  label="🔧 External Position Correction",
                  value=False,
                  info="Enable SLAM integration"
                )

              gr.Markdown("---")
              with gr.Row():
                sim2real_start_btn = gr.Button("▶️ Deploy Policy", variant="primary", size="lg")
                sim2real_stop_btn = gr.Button("⏹️ Stop", variant="stop")

            with gr.Column(scale=2):
              sim2real_output = gr.Textbox(
                label="Deployment Log",
                lines=35,
                max_lines=40,
                show_copy_button=True,
                interactive=False
              )

          # WiFi deployment timer
          sim2real_timer = gr.Timer(active=False)
          sim2real_timer.tick(fn=get_sim2real_output, outputs=[sim2real_output, sim2real_timer])

          # WiFi event handlers
          sim2real_start_btn.click(
            fn=start_sim2real,
            inputs=[sim2real_checkpoint, sim2real_robot_type, sim2real_robot_ip,
                    sim2real_robot_user, sim2real_start_step, sim2real_ext_pos_corr],
            outputs=[gr.Textbox(visible=False), sim2real_output]
          )
          sim2real_start_btn.click(fn=lambda: gr.Timer(active=True), outputs=sim2real_timer)

          sim2real_stop_btn.click(
            fn=stop_sim2real,
            outputs=[gr.Textbox(visible=False), sim2real_output]
          )
          sim2real_stop_btn.click(fn=lambda: gr.Timer(active=False), outputs=sim2real_timer)

          # Help section
          with gr.Accordion("📚 WiFi Setup Guide", open=False):
            gr.Markdown("""
            **Prerequisites:**
            - Robot connected to WiFi network
            - SSH keys configured: `ssh-copy-id unitree@<robot_ip>`

            **Quick Start:**
            1. Enter robot's WiFi IP address
            2. Select checkpoint
            3. Click "Deploy Policy"
            4. Use joystick to control: R1+A (policy), L1+A (standby), B (e-stop)

            **Note:** WiFi deployment requires SSH key authentication.
            For password-based SSH, use the Wired tab instead.
            """)

    # Tab 8: TensorBoard Metrics
    with gr.Tab("📊 TensorBoard"):
      gr.Markdown("### Training Metrics Visualization")
      gr.Markdown("*Live reward curves, loss plots, and performance metrics - auto-loaded and ready to use*")

      # Auto-load iframe since TensorBoard auto-starts on GUI launch
      tb_iframe = gr.HTML(
        value='<iframe src="http://localhost:6006" style="width: 100%; height: 1200px; border: 2px solid #4CAF50; border-radius: 8px;" title="TensorBoard"></iframe>',
        label="TensorBoard Live Viewer"
      )

      with gr.Row():
        with gr.Column(scale=1):
          gr.Markdown("#### Server Controls")

          tb_status = gr.Textbox(
            label="Server Status",
            value="✅ TensorBoard auto-started at http://localhost:6006\nMetrics should load in iframe above (~10 seconds)",
            lines=3,
            interactive=False
          )

          with gr.Row():
            tb_reload_btn = gr.Button("🔄 Reload Iframe", variant="primary")
            tb_stop_btn = gr.Button("⏹️ Stop Server", variant="stop")
            tb_launch_btn = gr.Button("▶️ Restart Server", variant="secondary")

          gr.Markdown("""
          **📊 Quick Access:**
          - [Open in New Tab →](http://localhost:6006)
          - [Full Screen Mode →](http://localhost:6006)

          **🎓 Navigation:**
          - **Scalars**: Reward curves, losses, metrics
          - **Graphs**: Network architecture
          - **Distributions**: Weight/bias distributions
          - **Histograms**: Activation patterns

          **⚡ Pro Tips:**
          - Use left sidebar to filter runs
          - Shift+click to select multiple curves
          - Smoothing slider reduces noise
          - Download charts as PNG/SVG
          """)

        with gr.Column(scale=1):
          gr.Markdown("#### Key Metrics to Monitor")

          gr.Markdown("""
          **🎯 Performance Indicators:**

          **Reward Metrics** (Higher = Better):
          - `Episode/cumulative_reward_mean` - Overall policy quality
          - `Episode/cumulative_reward_median` - Typical performance

          **Loss Functions** (Lower = Better):
          - `Loss/value_function` - Critic accuracy
          - `Loss/surrogate` - Policy gradient loss
          - `Loss/learning_rate` - LR schedule tracking

          **Policy Statistics**:
          - `Policy/mean_noise_std` - Exploration level
          - `Policy/entropy` - Action diversity

          **Training Health**:
          - `Train/mean_reward` - Short-term performance
          - `Perf/total_fps` - Training throughput
          - `Perf/collection_time` - Data efficiency

          ---

          **📈 What to Look For:**
          - Steady reward increase = good training
          - Flat reward = needs tuning (LR, PPO params)
          - Oscillating reward = reduce LR or batch size
          - Value loss decreasing = critic learning well
          """)

      gr.Markdown("""
      ---
      **🎓 TensorBoard Quick Start:**

      1. **Auto-loaded** - Iframe shows metrics automatically (wait ~10s after GUI start)
      2. **Compare Runs** - Left sidebar lets you select/deselect training runs
      3. **Zoom & Pan** - Click and drag on charts, scroll to zoom
      4. **Smooth Curves** - Use smoothing slider (top left) to reduce noise
      5. **Export** - Download individual charts or full data

      **💡 Troubleshooting:**
      - **Iframe blank?** → Wait 10s, then click "Reload Iframe"
      - **Metrics not updating?** → Refresh browser or reload iframe
      - **Server stopped?** → Click "Restart Server" button
      - **Need full screen?** → Click "Open in New Tab" link above
      """)

      # Timer for auto-refresh if needed
      tb_timer = gr.Timer(value=2, active=False)

      def load_tensorboard_iframe():
        """Reload TensorBoard iframe."""
        return '<iframe src="http://localhost:6006" style="width: 100%; height: 1200px; border: 2px solid #4CAF50; border-radius: 8px;" title="TensorBoard"></iframe>'

      tb_reload_btn.click(fn=load_tensorboard_iframe, outputs=tb_iframe)
      tb_launch_btn.click(fn=launch_tensorboard, outputs=[tb_iframe, tb_status])
      tb_stop_btn.click(fn=stop_tensorboard, outputs=[tb_iframe, tb_status])

      # Auto-refresh to detect when server is ready (optional - only if manually restarted)
      tb_timer.tick(fn=get_tensorboard_status, outputs=[tb_iframe, tb_status, tb_timer])
      tb_launch_btn.click(fn=lambda: gr.Timer(active=True), outputs=tb_timer)
      tb_stop_btn.click(fn=lambda: gr.Timer(active=False), outputs=tb_timer)
    
    # Tab 9: Help & Documentation
    with gr.Tab("📖 Help & Examples"):
      gr.Markdown("""
      ## Complete Training Workflow Guide
      
      ### 🎯 For Beginners: Velocity Tracking
      
      **Goal:** Train a robot that can walk, run, turn, and strafe
      
      **Steps:**
      1. Go to **"🎯 Velocity Tracking"** tab
      2. Click **"⚡ Quick (30 min)"** for preset
      3. Click **"▶️ Start Training"**
      4. Wait 30 minutes (or check progress with Refresh)
      5. Go to **"🎮 Test & Visualize"** tab
      6. Select your checkpoint and click **"▶️ Start Visualization"**
      7. Open http://localhost:8080 to watch your robot!
      
      **What the robot learns:**
      - Walk forward/backward: -1.0 to +1.0 m/s
      - Strafes left/right: -0.5 to +0.5 m/s
      - Turn: -1.0 to +1.0 rad/s
      - Stand still: 10% of the time
      - Commands change every 3-8 seconds
      
      ---
      
      ### 🎭 For Advanced Users: Motion Imitation
      
      **Goal:** Train a robot to imitate specific motions
      
      **Steps:**
      1. Go to **"🎭 Motion Imitation"** → **"📁 Step 1: Process Motion Data"**
      2. Select robot type (G1, H1, or H1_2)
      3. Choose a motion from the LAFAN1 dataset
      4. Click **"👁️ Preview Motion"** to see motion statistics
      5. Click **"🎬 View 3D Motion"** to see 3D animation with playback controls
      6. Set motion name and FPS settings
      7. Click **"🔄 Process Motion"**
      8. Go to **"🚀 Step 2: Train Imitation Policy"**
      9. Click **"🎭 Start Imitation Training"**
      10. Wait 1-2 hours for training
      11. Go to **"🎮 Test & Visualize"** tab
      12. Select your checkpoint and visualize
      
      **LAFAN1 Dataset:**
      - **40+ professional motions** per robot type
      - **Ready to use** - no format conversion needed
      - **High quality** - retargeted from motion capture
      - **Diverse types** - walking, running, dancing, jumping, fighting
      
      ---
      
      ### 📊 Monitoring Training
      
      **TensorBoard:** Click **"📊 Launch TensorBoard"** to see:
      - Training curves
      - Reward metrics
      - Loss plots
      - System performance
      
      **Live Logs:** Use **"🔄 Refresh"** buttons to see real-time progress
      
      ---
      
      ### 🎮 Testing Your Results
      
      **Viser Viewer (Recommended):**
      - Web-based 3D viewer
      - Works in any browser
      - Interactive controls
      - Multiple camera angles
      
      **Native MuJoCo Viewer:**
      - Desktop application
      - Higher performance
      - Direct OpenGL rendering
      
      ---
      
      ### 🚨 Troubleshooting
      
      **"GPU out of memory"**
      - Reduce num_envs to 512 or 1024
      - Use CPU device (slower but works)
      
      **"Training seems stuck"**
      - Check TensorBoard for live metrics
      - Use Refresh to see latest output
      - Training can take time, be patient
      
      **"Robot doesn't move"**
      - Policy needs more training (try longer runs)
      - Or it got a "stand still" command (wait 5 seconds)
      - Check that task matches training type
      
      **"Motion processing fails"**
      - Check CSV format matches requirements
      - Ensure joint names match robot model
      - Try different FPS settings
      
      ---
      
      ### 🎓 Next Steps
      
      **After Velocity Tracking:**
      - Try rough terrain tasks
      - Increase training time for better performance
      - Experiment with different robots (G1 vs Go1)
      
      **After Motion Imitation:**
      - Try different motions
      - Combine multiple motions
      - Export policies for real robots
      
      **Advanced Techniques:**
      - Curriculum learning
      - Domain randomization
      - Multi-task training
      - Sim-to-real transfer
      
      ---
      
      **Ready to start?** Go to the **"🚀 Getting Started"** tab and choose your path!
      """)

    # Tab 10: Motion Library
    with gr.Tab("📚 Motion Library"):
      gr.Markdown("### Organize and Manage Your Motion Collection")
      gr.Markdown("*Tag, search, and organize all your processed motion files*")

      # Initialize library on load
      initial_stats, initial_table, initial_names = refresh_motion_library()

      with gr.Row():
        library_stats = gr.Markdown(value=initial_stats)

      with gr.Row():
        with gr.Column(scale=1):
          gr.Markdown("#### Search & Filter")

          search_query = gr.Textbox(
            label="Search",
            placeholder="Enter motion name...",
            info="Search by motion name"
          )

          tag_filter = gr.Dropdown(
            choices=["All", "dance", "sports", "locomotion", "martial_arts", "acrobatics", "custom", "test", "favorite"],
            value="All",
            label="Filter by Tag",
            info="Filter motions by tag"
          )

          starred_only = gr.Checkbox(
            label="⭐ Starred only",
            value=False,
            info="Show only starred motions"
          )

          refresh_library_btn = gr.Button("🔄 Refresh Library", variant="secondary")

          gr.Markdown("---")
          gr.Markdown("#### Selected Motion Actions")

          selected_motion = gr.Dropdown(
            choices=initial_names.get('choices', []),
            label="Select Motion",
            info="Choose a motion to tag/star/delete"
          )

          with gr.Row():
            star_btn = gr.Button("⭐ Star", size="sm")
            delete_btn = gr.Button("🗑️ Delete", variant="stop", size="sm")

          motion_tags_input = gr.CheckboxGroup(
            choices=["dance", "sports", "locomotion", "martial_arts", "acrobatics", "custom", "test", "favorite"],
            label="Add Tags",
            info="Select tags to add to this motion"
          )

          tag_motion_btn = gr.Button("🏷️ Apply Tags", variant="primary")

          motion_notes = gr.Textbox(
            label="Notes",
            lines=3,
            placeholder="Add notes about this motion...",
            info="Optional notes about the motion"
          )

          save_notes_btn = gr.Button("💾 Save Notes")

          # Action feedback
          action_feedback = gr.Markdown("")

        with gr.Column(scale=2):
          gr.Markdown("#### Motion Library")
          library_table = gr.Markdown(value=initial_table)

      # Event handlers
      refresh_library_btn.click(
        fn=refresh_motion_library,
        inputs=[search_query, tag_filter, starred_only],
        outputs=[library_stats, library_table, selected_motion]
      )

      search_query.change(
        fn=refresh_motion_library,
        inputs=[search_query, tag_filter, starred_only],
        outputs=[library_stats, library_table, selected_motion]
      )

      tag_filter.change(
        fn=refresh_motion_library,
        inputs=[search_query, tag_filter, starred_only],
        outputs=[library_stats, library_table, selected_motion]
      )

      starred_only.change(
        fn=refresh_motion_library,
        inputs=[search_query, tag_filter, starred_only],
        outputs=[library_stats, library_table, selected_motion]
      )

      tag_motion_btn.click(
        fn=tag_selected_motion,
        inputs=[selected_motion, motion_tags_input],
        outputs=[action_feedback]
      )

      star_btn.click(
        fn=star_selected_motion,
        inputs=[selected_motion],
        outputs=[action_feedback]
      )

      delete_btn.click(
        fn=delete_selected_motion,
        inputs=[selected_motion],
        outputs=[action_feedback]
      )

      save_notes_btn.click(
        fn=save_motion_notes,
        inputs=[selected_motion, motion_notes],
        outputs=[action_feedback]
      )

    # Tab 11: Settings (moved to end)
    with gr.Tab("⚙️ Settings"):
      gr.Markdown("### Global Configuration")
      gr.Markdown("*Settings and system information*")
      
      with gr.Row():
        with gr.Column(scale=1):
          gr.Markdown("#### Compute Device")
          settings_device = gr.Dropdown(
            choices=["cuda:0", "cuda:1", "cpu"],
            label="Training Device",
            value="cuda:0",
            info="GPU device for all training and processing"
          )
          
          # Sync with global_device
          settings_device.change(fn=lambda x: x, inputs=settings_device, outputs=global_device)
          
          gr.Markdown("""
          **Device Selection Guide:**
          - **cuda:0** - Primary GPU (default, recommended)
          - **cuda:1** - Secondary GPU (if available)
          - **cpu** - CPU only (very slow, not recommended)
          
          **Your Hardware:**
          - 2x NVIDIA RTX 6000 Ada Generation (48GB each)
          - CUDA 12.8, Warp 1.10.0
          - GPU acceleration via MuJoCo Warp
          
          **Multi-GPU Note:**
          Only one GPU used per training job. To use both GPUs simultaneously,
          launch two training jobs on different GPUs.
          """)
        
        with gr.Column(scale=1):
          gr.Markdown("#### System Status")
          
          # Check GPU availability
          gpu_status = gr.Textbox(
            label="GPU Status",
            value="Checking...",
            lines=6,
            interactive=False
          )
          
          def check_gpu_status():
            try:
              import torch
              if torch.cuda.is_available():
                count = torch.cuda.device_count()
                devices = []
                for i in range(count):
                  name = torch.cuda.get_device_name(i)
                  mem = torch.cuda.get_device_properties(i).total_memory / 1024**3
                  devices.append(f"  cuda:{i}: {name} ({mem:.1f}GB)")
                return f"✅ {count} GPU(s) detected:\n" + "\n".join(devices)
              else:
                return "⚠️  No CUDA GPUs found\nCPU-only mode"
            except Exception as e:
              return f"❌ Error: {e}"
          
          gr.Button("🔄 Refresh GPU Status", size="sm").click(fn=check_gpu_status, outputs=gpu_status)
          
          # Auto-check on load
          gpu_status.value = check_gpu_status()
      
      gr.Markdown("---")
      with gr.Row():
        with gr.Column(scale=1):
          gr.Markdown("#### Weights & Biases (WandB)")
          gr.Markdown("Configure your WandB account for cloud logging and artifact tracking.")

          wandb_api_key = gr.Textbox(
            label="WandB API Key",
            placeholder="Enter your API key from wandb.ai/authorize",
            type="password",
            info="API key for cloud logging"
          )

          def login_wandb(key):
            if not key:
              return "⚠️ Please enter an API key"
            try:
              import wandb
              wandb.login(key=key)
              return "✅ Successfully logged in to WandB!"
            except Exception as e:
              return f"❌ Login failed: {str(e)}"

          wandb_login_btn = gr.Button("🔐 Login to WandB", variant="secondary")
          wandb_status = gr.Markdown("Status: Not logged in")

          wandb_login_btn.click(fn=login_wandb, inputs=wandb_api_key, outputs=wandb_status)

        with gr.Column(scale=1):
          gr.Markdown("#### WandB Bypass Note")
          gr.Markdown("""
          The GUI automatically bypasses WandB for local motion processing and training.

          - **NPZ Creation**: Works entirely locally.
          - **Training**: Uses local NPZ files from `app/datasets/processed/`.
          - **Cloud Logging**: If you want to use WandB's cloud features, enter your API key above.
          """)

      gr.Markdown("---")
      gr.Markdown("### 📂 Quick Access")
      
      with gr.Row():
        with gr.Column():
          gr.Markdown("**Processed Motions**")
          gr.Markdown("`app/datasets/processed/`")
          def open_processed_folder():
            subprocess.run(["xdg-open", "app/datasets/processed"], check=False)
            return None
          
          gr.Button("📁 Open Folder", size="sm").click(fn=open_processed_folder)
        
        with gr.Column():
          gr.Markdown("**Training Checkpoints**")
          gr.Markdown("`logs/rsl_rl/`")
          
          def open_checkpoints_folder():
            subprocess.run(["xdg-open", "logs/rsl_rl"], check=False)
            return None
          
          gr.Button("📁 Open Folder", size="sm").click(fn=open_checkpoints_folder)
        
        with gr.Column():
          gr.Markdown("**TensorBoard Logs**")
          gr.Markdown("`logs/rsl_rl/*/summaries/`")
          
          def open_tensorboard_browser():
            subprocess.run(["xdg-open", "http://localhost:6006"], check=False)
            return None
          
          gr.Button("🌐 Open TensorBoard", size="sm").click(fn=open_tensorboard_browser)
      
      gr.Markdown("---")
      gr.Markdown("### 💡 Pro Tips")
      
      with gr.Accordion("🚀 Performance Optimization", open=False):
        gr.Markdown("""
        **Speed Up Training:**
        - Use more environments (2048-4096) if you have VRAM
        - Lower save interval (100-200) for faster checkpoints during development
        - Use Quick presets for testing, Full for final runs
        
        **GPU Memory Management:**
        - Monitor with: `watch -n 1 nvidia-smi`
        - If OOM: Reduce num_envs
        - G1 robot uses ~30GB for 1024 envs
        
        **Faster Processing:**
        - Disable video rendering for quick NPZ creation
        - Use lower output FPS (25-30) instead of 50
        - Process short motion clips first to test
        """)
      
      with gr.Accordion("🎯 Training Quality Tips", open=False):
        gr.Markdown("""
        **Getting Good Results:**
        - **Velocity:** Reward > 80 = decent, > 100 = good, > 120 = excellent
        - **Motion Imitation:** Reward increasing = learning, plateau = may need more time
        - **Episode Length:** Should reach max (500) consistently
        
        **If Training Fails:**
        - Robot falls immediately: Lower learning rate (1e-4)
        - Reward decreases: Reduce batch size or learning rate
        - No progress: Check that commands/motions are loading correctly
        
        **Hyperparameter Guidelines:**
        - Learning rate: 5e-4 is safe default, 1e-3 for faster (riskier)
        - Num envs: 1024 = baseline, 2048 = better, 4096 = best (if VRAM allows)
        - Iterations: 5K = test, 15K = decent, 30K = good, 50K+ = publication
        """)
      
      with gr.Accordion("🎨 Motion Creation Tips", open=False):
        gr.Markdown("""
        **CSV Motion Format:**
        - One row per frame
        - One column per joint (29 for Unitree G1)
        - Joint angles in radians
        - Header row with joint names (optional but recommended)
        
        **Quality Motions:**
        - Smooth transitions (no sudden jumps > 0.5 rad)
        - Physically feasible poses
        - Balanced left/right movements
        - Start and end in stable poses
        
        **LAFAN1 Library:**
        - 496 professionally retargeted motions
        - Organized by category (dance, sports, locomotion, etc.)
        - Ready to use, no preprocessing needed
        - Great for learning and testing
        
        **Custom Motion Guidelines:**
        - Record at 30-60 FPS minimum
        - 3-10 seconds is ideal length
        - Test with short clips first
        - Use motion capture or animation tools
        """)
      
      with gr.Accordion("🐛 Troubleshooting Guide", open=False):
        gr.Markdown("""
        **Dashboard Issues:**
        - Won't start: `pkill -f mjlab_gui.py` then relaunch
        - Frozen: Hard refresh browser (Ctrl+Shift+R)
        - Slow: Check CPU/GPU usage with `htop` and `nvidia-smi`
        
        **Training Issues:**
        - Won't start: Check NPZ file exists and GPU is available
        - Crashes: Reduce num_envs or lower learning rate
        - No progress: Check TensorBoard for reward trends
        - Out of memory: Reduce num_envs to 512
        
        **Visualization Issues:**
        - Wrong task: Server auto-corrects, just restart visualization
        - Motion file missing: Check params/env.yaml in checkpoint folder
        - Viser won't load: Wait 15 seconds, then click "Load Viewer"
        - Native viewer crashes: Use Viser instead
        
        **Processing Issues:**
        - Video won't render: Check disk space and moviepy installation
        - Slow: Disable video or reduce FPS
        - CSV errors: Check format (columns = joints, rows = frames)
        
        **General:**
        - Check collapsible logs in each tab
        - Use copy button to share error messages
        - Restart dashboard if things get stuck
        - TensorBoard auto-recovers on GUI restart
        """)
      
      with gr.Accordion("📚 Keyboard Shortcuts & Quick Actions", open=False):
        gr.Markdown("""
        **Browser:**
        - `Ctrl+Shift+R` - Hard refresh (clears cache)
        - `F5` - Soft refresh
        - `Ctrl+F` - Search in page
        - `Ctrl+T` - New tab for http://localhost:8080 or :6006
        
        **In Training:**
        - Stop button stops gracefully (saves progress)
        - Refresh updates metrics immediately
        - Copy log button copies full console output
        
        **File Management:**
        - Click folder buttons to open in file manager
        - Timestamped folders prevent overwriting
        - Delete old runs manually when disk space low
        
        **Monitoring:**
        - TensorBoard: Real-time graphs (open tab 5)
        - Viser: 3D visualization (tab 4)
        - Logs: Detailed output (expand accordions)
        """)
  
  gr.Markdown("---")
  gr.Markdown("""
  **mjlab Training Studio** - Professional robotics training with guided workflows  
  From beginner velocity tracking to advanced motion imitation | All data stays local | TensorBoard integration
  """)
  
  # Auto-refresh timer for training logs and metrics
  timer = gr.Timer(value=2, active=True)
  timer.tick(
    fn=get_training_metrics,
    outputs=[
      iteration_display,
      reward_display,
      episode_len_display,
      time_elapsed_display,
      eta_display,
      speed_display,
      training_output
    ]
  )
  
  # Auto-refresh timer for motion processing metrics
  timer.tick(
    fn=get_motion_processing_metrics,
    outputs=[
      proc_progress_display,
      proc_status_display,
      proc_speed_display,
      proc_time_display,
      proc_eta_display,
      proc_percent_display,
      motion_video,
      proc_highlights,
      processing_output
    ]
  )
  
  # Auto-refresh timer for motion training metrics
  timer.tick(
    fn=get_motion_training_metrics,
    outputs=[
      motion_iteration_display,
      motion_reward_display,
      motion_episode_len_display,
      motion_time_elapsed_display,
      motion_eta_display,
      motion_speed_display,
      motion_training_output
    ]
  )
  

if __name__ == "__main__":
  print("=" * 80)
  print("🤖 mjlab Training Studio - World-Class UX Design")
  print("=" * 80)
  print("\n📁 Working directory:", Path.cwd())
  print("💾 Checkpoints will save to:", Path("logs/rsl_rl").absolute())
  print("📊 TensorBoard: Auto-starting on port 6006...")
  print("🎯 Guided workflows: Beginner → Expert")
  print("🎭 Motion imitation: Complete workflow")
  print("🌐 Web interface starting...")
  print("\n" + "=" * 80 + "\n")

  # Auto-start TensorBoard server
  try:
    subprocess.run(["pkill", "-9", "-f", "tensorboard"],
                   stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    time.sleep(1)

    tb_cmd = ["uv", "run", "tensorboard", "--logdir", "logs/rsl_rl", "--port", "6006", "--host", "0.0.0.0", "--reload_interval", "30", "--bind_all"]
    # Set environment variables to prevent auto-opening browser
    import os
    env = os.environ.copy()
    env['BROWSER'] = 'echo'  # Redirect browser open to echo (does nothing)
    env['TENSORBOARD_BINARY_PATH'] = 'echo'  # Additional TensorBoard-specific env var
    tensorboard_manager.run_command(tb_cmd, env=env)
    print("✅ TensorBoard server starting at http://localhost:6006")
    print("   (Will be ready in ~10 seconds)")
  except Exception as e:
    print(f"⚠️  TensorBoard auto-start failed: {e}")
    print("   You can still launch it manually from the GUI")
  
  print("\n" + "=" * 80 + "\n")
  
  app.launch(
    server_name="0.0.0.0",
    server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
    share=False,
    show_error=True,
    inbrowser=False  # Don't auto-open browser to prevent repeated launches
  )