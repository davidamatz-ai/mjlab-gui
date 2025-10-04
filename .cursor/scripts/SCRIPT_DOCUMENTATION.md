# mjlab Custom Scripts Documentation

## Overview

Custom scripts created to enhance mjlab functionality and provide workarounds for existing limitations.

## Scripts

### 1. **visualize_checkpoint.py**
**Location**: `app/scripts/visualize_checkpoint.py`

**Purpose**: Visualize trained checkpoints without WandB dependencies

**Problem Solved**: The original `play.py` script has a bug where it requires a `motion_file` parameter even for velocity tracking tasks, which don't use motion files.

**Usage**:
```bash
# Basic usage
uv run python .cursor/scripts/visualize_checkpoint.py logs/rsl_rl/g1_velocity/2025-10-03_22-28-30/model_499.pt

# With options
uv run python .cursor/scripts/visualize_checkpoint.py model_499.pt Mjlab-Velocity-Flat-Unitree-G1-Play viser cuda:0
```

**Parameters**:
- `checkpoint_path`: Path to .pt checkpoint file
- `task`: Task name (default: Mjlab-Velocity-Flat-Unitree-G1-Play)
- `viewer_type`: "viser" or "native" (default: viser)
- `device`: "cuda:0", "cuda:1", or "cpu" (default: cuda:0)

**Features**:
- ✅ **No WandB required** - Works with local checkpoints
- ✅ **Auto-registration** - Imports task modules automatically
- ✅ **Device flexibility** - Supports multiple devices
- ✅ **Viewer options** - Viser web viewer or native MuJoCo
- ✅ **Error handling** - Clear error messages and validation

**Integration**: Used by the GUI for checkpoint visualization

---

## Technical Details

### **visualize_checkpoint.py Implementation**

#### Core Functionality:
```python
def visualize(checkpoint_path: str, task: str, viewer_type: str, device: str):
    """Visualize a trained checkpoint."""
    
    # 1. Load configurations
    env_cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    agent_cfg = load_cfg_from_registry(task, "rl_cfg_entry_point")
    
    # 2. Create environment
    env = gym.make(task, cfg=env_cfg, device=device)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    
    # 3. Load checkpoint
    runner = OnPolicyRunner(env, asdict(agent_cfg), log_dir=str(checkpoint_path.parent), device=device)
    runner.load(str(checkpoint_path), map_location=device)
    policy = runner.get_inference_policy(device=device)
    
    # 4. Start visualization
    if viewer_type == "viser":
        ViserViewer(env, policy, render_all_envs=False).run()
    else:
        NativeMujocoViewer(env, policy, render_all_envs=False).run()
```

#### Key Features:
- **Task Registration**: Automatically imports velocity and tracking task modules
- **Environment Setup**: Creates single-environment for visualization
- **Checkpoint Loading**: Uses OnPolicyRunner for proper model loading
- **Viewer Selection**: Supports both web and native viewers

#### Error Handling:
- **File validation**: Checks checkpoint existence
- **Device fallback**: Automatic CPU fallback if CUDA unavailable
- **Task validation**: Ensures task is registered
- **Environment cleanup**: Proper resource management

---

## Integration with mjlab

### **GUI Integration**
The script is called by the GUI's visualization tab:
```python
cmd = [
    "uv", "run", "python",
    ".cursor/scripts/visualize_checkpoint.py",
    actual_path, task, viewer_type, device
]
```

### **Workflow Integration**
1. **Training**: Creates checkpoints in `logs/rsl_rl/`
2. **GUI**: Lists available checkpoints
3. **Visualization**: Loads and displays policy
4. **Viewer**: Shows robot behavior in 3D

---

## Comparison with Original Scripts

### **play.py Issues**:
- ❌ Requires `motion_file` for all tasks
- ❌ WandB dependency for local checkpoints
- ❌ Complex argument handling
- ❌ Limited error messages

### **visualize_checkpoint.py Solutions**:
- ✅ **No motion_file required** for velocity tasks
- ✅ **Pure local operation** - no cloud dependencies
- ✅ **Simple argument handling** - clear parameters
- ✅ **Comprehensive error handling** - helpful messages

---

## Usage Examples

### **Basic Visualization**:
```bash
# Visualize latest velocity tracking checkpoint
uv run python app/scripts/visualize_checkpoint.py logs/rsl_rl/g1_velocity/2025-10-03_22-28-30/model_499.pt
```

### **Custom Configuration**:
```bash
# Use native MuJoCo viewer on CPU
uv run python .cursor/scripts/visualize_checkpoint.py model_499.pt Mjlab-Velocity-Flat-Unitree-G1-Play native cpu
```

### **GUI Integration**:
```bash
# GUI automatically calls the script with proper parameters
# User selects checkpoint → GUI calls script → Opens viewer
```

---

## Future Enhancements

### **Planned Features**:
- **Batch visualization**: Multiple checkpoints
- **Comparison mode**: Side-by-side policy evaluation
- **Export functionality**: Save visualization videos
- **Performance metrics**: Real-time policy analysis

### **Technical Improvements**:
- **Async execution**: Non-blocking visualization
- **Memory optimization**: Efficient checkpoint loading
- **Error recovery**: Automatic retry mechanisms
- **Logging**: Detailed operation logs

---

## Troubleshooting

### **Common Issues**:

#### **"Environment doesn't exist"**
```bash
# Solution: Ensure task modules are imported
import mjlab.tasks.velocity
import mjlab.tasks.tracking
```

#### **"Checkpoint not found"**
```bash
# Solution: Verify file path
ls -la logs/rsl_rl/g1_velocity/2025-10-03_22-28-30/model_499.pt
```

#### **"CUDA out of memory"**
```bash
# Solution: Use CPU device
uv run python .cursor/scripts/visualize_checkpoint.py model_499.pt Mjlab-Velocity-Flat-Unitree-G1-Play viser cpu
```

#### **"Viewer won't start"**
```bash
# Solution: Check port availability
netstat -tlnp | grep :8080
```

### **Debug Information**:
- **Checkpoint path**: Absolute path display
- **Task registration**: Import status
- **Device selection**: GPU/CPU usage
- **Environment setup**: Configuration details

---

## Development Notes

### **Code Quality**:
- **Type hints**: Full type annotation
- **Error handling**: Comprehensive try-catch blocks
- **Documentation**: Inline comments and docstrings
- **Modularity**: Clean function separation

### **Testing**:
- **Unit tests**: Individual function testing
- **Integration tests**: End-to-end workflow
- **Error tests**: Failure scenario handling
- **Performance tests**: Resource utilization

### **Maintenance**:
- **Version compatibility**: mjlab version tracking
- **Dependency management**: Package version monitoring
- **Bug fixes**: Issue tracking and resolution
- **Feature requests**: Enhancement planning

This script provides a robust, user-friendly solution for checkpoint visualization that integrates seamlessly with the mjlab ecosystem.
