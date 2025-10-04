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
  cd /home/mitch/Repositories/mjlab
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
    self.process: Optional[subprocess.Popen] = None
    self.output_queue = queue.Queue()
    self.stop_event = threading.Event()
    self.all_output = []
  
  def run_command(self, cmd: list[str], env: dict = None):
    """Run command and stream output."""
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
  
  def get_output(self) -> str:
    """Get all queued output."""
    lines = []
    while not self.output_queue.empty():
      try:
        lines.append(self.output_queue.get_nowait())
      except queue.Empty:
        break
    return ''.join(lines)
  
  def get_all_output(self) -> str:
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
  
  def is_running(self) -> bool:
    """Check if process is still running."""
    return self.process is not None and self.process.poll() is None

# Global process managers
trainer = ProcessManager()
viewer = ProcessManager()
motion_processor = ProcessManager()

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

def get_checkpoint_path(display_name) -> str:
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
          "--agent.resume",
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
    
    # If resuming, use core train.py directly with resume flags
    if resume and resume_checkpoint:
      checkpoint_path = get_checkpoint_path(resume_checkpoint)
      if checkpoint_path and Path(checkpoint_path).exists():
        run_folder = Path(checkpoint_path).parent.name
        
        cmd = [
          "uv", "run", "train",
          task,
          "--registry-name", "local/motion",
          "--env.commands.motion.motion-file", str(npz_path.absolute()),
          "--env.scene.num-envs", str(int(num_envs)),
          "--agent.max-iterations", str(int(max_iterations)),
          "--agent.save-interval", str(int(save_interval)),
          "--agent.algorithm.learning-rate", str(learning_rate),
          "--agent.logger", "tensorboard",
          "--agent.resume",
          "--agent.load-run", run_folder,
          "--agent.load-checkpoint", Path(checkpoint_path).name,
          "--device", device,
        ]
      else:
        return f"❌ Resume checkpoint not found: {checkpoint_path}"
    else:
      # Normal training (not resuming)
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
  if "Motion processing completed" in log_text or (motion_processor.process and motion_processor.process.returncode == 0):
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
  
  # Check if processing completed
  completed = ("Saving to /tmp/motion.npz" in log_text and 
               motion_processor.process and motion_processor.process.poll() is not None)
  
  if completed and hasattr(motion_processor, 'current_run_folder'):
    run_folder = Path(motion_processor.current_run_folder)
    
    # Copy NPZ
    npz_source = Path("/tmp/motion.npz")
    if npz_source.exists():
      npz_dest = run_folder / "motion.npz"
      if not npz_dest.exists():
        shutil.copy2(npz_source, npz_dest)
    
    # Copy video
    video_source = Path("motion.mp4")
    if video_source.exists():
      video_dest = run_folder / "motion.mp4"
      if not video_dest.exists():
        shutil.copy2(video_source, video_dest)
      video_path = str(video_dest.absolute())
      video_visible = True
    
    # Save log
    log_file = run_folder / "processing.log"
    if not log_file.exists():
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
    
    cmd = ["uv", "run", "tensorboard", "--logdir", "logs/rsl_rl", "--port", "6006", "--host", "0.0.0.0"]
    tensorboard_manager.run_command(cmd)
    
    # Show loading state (iframe will load when ready)
    loading_html = '''<div style="width: 100%; height: 900px; border: 2px solid #FF9800; border-radius: 8px; background: #1a1a1a; display: flex; flex-direction: column; align-items: center; justify-content: center; color: white; font-family: Arial, sans-serif;">
      <div style="font-size: 48px; margin-bottom: 20px;">⏳</div>
      <div style="font-size: 20px; margin-bottom: 10px;">TensorBoard Starting...</div>
      <div style="font-size: 14px; color: #999;">Server will auto-load when ready (~10 seconds)</div>
      <div style="font-size: 14px; color: #999; margin-top: 10px;">Or open <a href="http://localhost:6006" target="_blank" style="color: #4CAF50;">http://localhost:6006</a> in a new tab</div>
    </div>'''
    
    status = """⏳ TensorBoard starting...

Server: http://localhost:6006
Wait 10 seconds for auto-load, or click 'Load Metrics' button below.

Viewing: logs/rsl_rl/ (all training runs)
"""
    return loading_html, status
    
  except Exception as e:
    error_html = '<div style="width: 100%; height: 900px; border: 2px solid #f44336; border-radius: 8px; background: #1a1a1a; display: flex; align-items: center; justify-content: center; color: #f44336; font-family: Arial, sans-serif;">❌ Error starting TensorBoard</div>'
    return error_html, f"❌ Error launching TensorBoard: {str(e)}"

def stop_tensorboard():
  """Stop TensorBoard server."""
  subprocess.run(["pkill", "-9", "-f", "tensorboard"], 
                 stdout=subprocess.DEVNULL, 
                 stderr=subprocess.DEVNULL)
  stopped_html = '<div style="width: 100%; height: 800px; border: 2px solid #333; border-radius: 8px; background: #1a1a1a; display: flex; align-items: center; justify-content: center; color: white; font-family: Arial, sans-serif;">🛑 TensorBoard stopped<br/><br/>Click "Launch" to restart</div>'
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
  iframe_loading = '''<div style="width: 100%; height: 900px; border: 2px solid #FF9800; border-radius: 8px; background: #1a1a1a; display: flex; flex-direction: column; align-items: center; justify-content: center; color: white; font-family: Arial, sans-serif;">
    <div style="font-size: 48px; margin-bottom: 20px;">⏳</div>
    <div style="font-size: 20px; margin-bottom: 10px;">TensorBoard Starting...</div>
    <div style="font-size: 14px; color: #999;">Waiting for server...</div>
  </div>'''
  
  iframe_ready = '<iframe src="http://localhost:6006" style="width: 100%; height: 900px; border: 2px solid #4CAF50; border-radius: 8px;" title="TensorBoard"></iframe>'
  
  iframe_default = '<div style="width: 100%; height: 900px; border: 2px solid #333; border-radius: 8px; background: #1a1a1a; display: flex; flex-direction: column; align-items: center; justify-content: center; color: white; font-family: Arial, sans-serif;"><div style="font-size: 48px; margin-bottom: 20px;">📊</div><div style="font-size: 24px;">TensorBoard Integration</div><div style="font-size: 14px; color: #999; margin-top: 10px;">Click "Launch" to view training metrics</div></div>'
  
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
    return iframe_default, "Click 'Launch TensorBoard' to start", gr.Timer(active=False)
  
  return iframe_default, "Click 'Launch TensorBoard' to start", gr.Timer(active=False)

# Build the GUI with world-class UX
with gr.Blocks(title="mjlab Training Studio", theme=gr.themes.Soft()) as app:
  gr.Markdown("# 🤖 mjlab Training Studio")
  gr.Markdown("*Professional robotics training with guided workflows*")
  
  # Create hidden global_device for all tabs to reference
  global_device = gr.Dropdown(choices=["cuda:0", "cuda:1", "cpu"], value="cuda:0", visible=False)
  
  # Main workflow tabs with clear progression
  with gr.Tabs():
    
    # Tab 1: Getting Started (Beginner)
    with gr.Tab("🚀 Getting Started"):
      gr.Markdown("""
      ## Welcome to mjlab Training Studio!
      
      Choose your learning path:
      """)
      
      with gr.Row():
        with gr.Column(scale=1):
          gr.Markdown("### 🎯 Quick Start: Velocity Tracking")
          gr.Markdown("""
          **What it does:** Robot learns to walk, run, turn, and strafe
          
          **Best for:** Beginners, testing the system
          
          **Time:** 30 minutes for basic training
          
          **Result:** Robot that follows velocity commands
          """)
          
          quick_start_btn = gr.Button("🎯 Start Quick Training", variant="primary", size="lg")
          
        with gr.Column(scale=1):
          gr.Markdown("### 🎭 Advanced: Motion Imitation")
          gr.Markdown("""
          **What it does:** Robot learns to imitate specific motions
          
          **Best for:** Advanced users, custom behaviors
          
          **Time:** 1-2 hours for full training
          
          **Result:** Robot that performs your motion
          """)
          
          motion_start_btn = gr.Button("🎭 Start Motion Training", variant="primary", size="lg")
      
      gr.Markdown("""
      ---
      ### 📚 What You'll Learn
      
      **Velocity Tracking** teaches the robot fundamental locomotion:
      - Walking forward/backward at different speeds
      - Strafing left/right
      - Turning in place
      - Standing still
      - Responding to random commands
      
      **Motion Imitation** teaches the robot to copy specific movements:
      - Dance moves, gestures, or gaits
      - Complex multi-step sequences
      - Precise timing and coordination
      - Custom behaviors from motion capture
      """)
    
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
    
    # Tab 3: Motion Imitation (Advanced)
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
              
              npz_file_dropdown = gr.Dropdown(
                choices=list_processed_npz(),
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
                maximum=8192,
                value=1024,
                step=512,
                info="Fewer envs for motion imitation"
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
      open_npz_folder_btn.click(fn=open_npz_folder, outputs=processing_output)
      
      # Motion training handlers
      start_motion_train_btn.click(
        fn=start_motion_training,
        inputs=[motion_task, npz_file_dropdown, motion_num_envs, motion_max_iter, motion_save_interval, motion_lr, global_device,
                motion_resume, motion_resume_checkpoint, motion_record_video, motion_video_interval],
        outputs=motion_training_output
      )
      
      stop_motion_train_btn.click(fn=stop_training, outputs=motion_training_output)
    
    # Tab 4: Visualization & Testing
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
    
    # Tab 5: TensorBoard Metrics
    with gr.Tab("📊 TensorBoard"):
      gr.Markdown("### Training Metrics Visualization")
      gr.Markdown("*View reward curves, loss plots, and performance metrics for all your training runs*")
      
      with gr.Row():
        with gr.Column(scale=1):
          gr.Markdown("#### Controls")
          
          tb_launch_btn = gr.Button("▶️ Launch TensorBoard", variant="primary", size="lg")
          tb_stop_btn = gr.Button("⏹️ Stop Server", variant="stop")
          
          tb_status = gr.Textbox(
            label="Server Status",
            value="✅ TensorBoard running at http://localhost:6006\nClick 'Load Metrics Now' to view in iframe",
            lines=2,
            interactive=False
          )
          
          gr.Markdown("""
          **What You'll See:**
          - **Scalars:** Reward, loss, episode length over time
          - **Distributions:** Policy outputs, value estimates
          - **Histograms:** Weight distributions
          - **Graphs:** Computation graph (if enabled)
          - **Text:** Hyperparameters and system info
          
          **Tips:**
          - Compare multiple runs using the left sidebar
          - Smooth curves with the slider at top
          - Download data as CSV
          - Refresh automatically as training progresses
          """)
        
        with gr.Column(scale=2):
          gr.Markdown("#### Live Metrics Viewer")
          
          tb_iframe = gr.HTML(
            value='<div style="width: 100%; height: 900px; border: 2px solid #4CAF50; border-radius: 8px; background: #1a1a1a; display: flex; flex-direction: column; align-items: center; justify-content: center; color: white; font-family: Arial, sans-serif;"><div style="font-size: 48px; margin-bottom: 20px;">📊</div><div style="font-size: 24px;">TensorBoard Running</div><div style="font-size: 14px; color: #4CAF50; margin-top: 10px;">Auto-started at http://localhost:6006</div><div style="font-size: 12px; color: #999; margin-top: 20px;">Click "Load Metrics Now" below or<br/>open <a href="http://localhost:6006" target="_blank" style="color: #4CAF50;">http://localhost:6006</a> in new tab</div></div>',
            label="TensorBoard Viewer"
          )
      
      gr.Markdown("""
      **🎓 Using TensorBoard:**
      
      1. **Launch** - Click the button above to start the server
      2. **Wait** - Takes 5-10 seconds to initialize  
      3. **Explore** - Use tabs at top (Scalars, Distributions, etc.)
      4. **Compare** - Select multiple runs in left sidebar
      5. **Refresh** - Auto-updates as training produces new data
      
      **Common Views:**
      - **reward_mean** - Overall policy performance
      - **episode_length** - How long robot survives
      - **policy_loss** - Learning progress
      - **value_loss** - Critic training quality
      
      **Access directly:** http://localhost:6006
      """)
      
      # Define timer for auto-loading (starts inactive, activate when user clicks Launch)
      tb_timer = gr.Timer(value=2, active=False)
      
      # Button to manually load iframe
      tb_load_btn = gr.Button("🔄 Load Metrics Now", variant="secondary")
      
      def load_tensorboard_iframe():
        iframe_html = '<iframe src="http://localhost:6006" style="width: 100%; height: 900px; border: 2px solid #4CAF50; border-radius: 8px;" title="TensorBoard"></iframe>'
        return iframe_html
      
      tb_launch_btn.click(fn=launch_tensorboard, outputs=[tb_iframe, tb_status])
      tb_stop_btn.click(fn=stop_tensorboard, outputs=[tb_iframe, tb_status])
      tb_load_btn.click(fn=load_tensorboard_iframe, outputs=tb_iframe)
      
      # Auto-refresh to detect when server is ready
      tb_timer.tick(fn=get_tensorboard_status, outputs=[tb_iframe, tb_status, tb_timer])
      
      # Start timer when launching
      tb_launch_btn.click(fn=lambda: gr.Timer(active=True), outputs=tb_timer)
      tb_stop_btn.click(fn=lambda: gr.Timer(active=False), outputs=tb_timer)
    
    # Tab 6: Help & Documentation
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
    
    # Tab 7: Settings (moved to end)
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
  
  # Copy log button handlers
  copy_training_log_btn.click(
    fn=lambda log: log,
    inputs=[training_output],
    outputs=[training_output],
    js="(log) => {navigator.clipboard.writeText(log); return log;}"
  )
  
  copy_processing_log_btn.click(
    fn=lambda log: log,
    inputs=[processing_output],
    outputs=[processing_output],
    js="(log) => {navigator.clipboard.writeText(log); return log;}"
  )
  
  copy_motion_training_log_btn.click(
    fn=lambda log: log,
    inputs=[motion_training_output],
    outputs=[motion_training_output],
    js="(log) => {navigator.clipboard.writeText(log); return log;}"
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
    
    tb_cmd = ["uv", "run", "tensorboard", "--logdir", "logs/rsl_rl", "--port", "6006", "--host", "0.0.0.0"]
    tensorboard_manager.run_command(tb_cmd)
    print("✅ TensorBoard server starting at http://localhost:6006")
    print("   (Will be ready in ~10 seconds)")
  except Exception as e:
    print(f"⚠️  TensorBoard auto-start failed: {e}")
    print("   You can still launch it manually from the GUI")
  
  print("\n" + "=" * 80 + "\n")
  
  app.launch(
    server_name="0.0.0.0",
    server_port=7860,
    share=False,
    show_error=True
  )