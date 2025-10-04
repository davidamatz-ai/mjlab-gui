# mjlab Training Studio Application Layer

**DISCLAIMER:** This directory contains AI-generated code created on October 4, 2025 during an interactive development session. All files have been tested and are functional, but should be reviewed before production deployment.

## Overview

The `app/` directory contains user-facing applications and tools that extend the core mjlab framework without modifying it. This separation ensures the core library remains clean while providing convenient workflows for researchers and practitioners.

## Directory Structure

```
app/
├── gui/
│   └── mjlab_gui.py          # Main Gradio web dashboard
├── scripts/
│   ├── process_motion_local.py     # Motion processing wrapper
│   ├── train_motion_local.py       # Training wrapper with WandB bypass
│   └── visualize_checkpoint.py     # Checkpoint visualization script
└── datasets/
    ├── LAFAN1_Retargeting_Dataset/ # Pre-processed motion library (496 motions)
    └── processed/                   # User-processed motion outputs
```

## Components

### 1. GUI Dashboard (`gui/mjlab_gui.py`)

**Purpose:** Professional web interface for the complete robot training workflow

**Features:**
- **Velocity Tracking:** Train robots to follow movement commands
- **Motion Imitation:** Process and train on custom motions
- **Dataset Browser:** 496 pre-made LAFAN1 motions
- **Visualization:** Interactive 3D viewer for trained policies
- **Live Metrics:** Real-time progress tracking with auto-refresh
- **TensorBoard Integration:** Training metric visualization

**Launch:**
```bash
cd /home/mitch/Repositories/mjlab
uv run --with gradio python app/gui/mjlab_gui.py
```

**Access:** http://localhost:7860

### 2. Motion Processing Wrapper (`scripts/process_motion_local.py`)

**Purpose:** Process CSV motion files locally without WandB dependencies

**Key Innovation:**
- Monkey-patches `wandb.init` to prevent authentication errors
- Ensures video rendering completes even if WandB upload fails
- Creates organized timestamped folders with NPZ + video + logs

**Called by:** mjlab_gui.py (Motion Imitation → Step 1)

### 3. Training Wrapper (`scripts/train_motion_local.py`)

**Purpose:** Enable local motion imitation training without WandB artifact downloads

**Key Innovation:**
- Monkey-patches `wandb.Api.artifact` to use local NPZ files
- Adds motion name to checkpoint folder for easy identification
- Bypasses cloud dependencies while preserving full functionality

**Called by:** mjlab_gui.py (Motion Imitation → Step 2)

### 4. Visualization Script (`scripts/visualize_checkpoint.py`)

**Purpose:** Load and visualize trained checkpoints with automatic configuration

**Key Innovation:**
- Auto-detects motion file from checkpoint's `env.yaml`
- Handles both velocity and tracking tasks seamlessly
- Supports embedded iframe and standalone viewers

**Called by:** mjlab_gui.py (Test & Visualize tab)

## Workflow Integration

### Complete Motion Imitation Pipeline:

```
1. Process Motion (GUI Step 1)
   ├─→ User uploads CSV or selects from LAFAN1
   ├─→ process_motion_local.py runs
   ├─→ Output: app/datasets/processed/<motion>_<timestamp>/
   │           ├── motion.npz
   │           ├── motion.mp4
   │           └── processing.log
   │
2. Train on Motion (GUI Step 2)
   ├─→ User selects processed NPZ file
   ├─→ train_motion_local.py runs
   ├─→ Output: logs/rsl_rl/g1_tracking/<timestamp>_<motion_name>/
   │           ├── model_*.pt (checkpoints)
   │           └── params/env.yaml (contains motion_file path)
   │
3. Visualize Result (GUI Test & Visualize)
   ├─→ visualize_checkpoint.py loads checkpoint
   ├─→ Reads motion_file from env.yaml
   ├─→ Launches Viser 3D viewer
   └─→ User sees robot performing trained motion!
```

## Technical Details

### WandB Bypass Strategy

The core mjlab scripts expect WandB for:
- Motion artifact storage (csv_to_npz.py)
- Motion artifact download (train.py)

Our wrappers provide local alternatives:
1. **process_motion_local.py:** Patches `wandb.init()` to return mock run object
2. **train_motion_local.py:** Patches `wandb.Api.artifact()` to return local paths

This approach:
- ✅ Doesn't modify core mjlab code
- ✅ Preserves WandB functionality for users who have it
- ✅ Allows local-only workflows
- ✅ Restores original WandB methods after execution

### Process Management

The GUI uses `ProcessManager` class to:
- Run scripts in background subprocesses
- Stream stdout/stderr in real-time
- Parse output for metrics (iterations, rewards, FPS, etc.)
- Handle process termination gracefully

### Auto-Refresh Dashboards

All three training/processing dashboards use `gr.Timer`:
- Polls every 2 seconds for new output
- Parses logs to extract metrics
- Updates progress bars and status displays
- Stops automatically when complete

### Motion File Resolution

For tracking checkpoint visualization:
1. **Primary:** Read from `logs/rsl_rl/<exp>/<run>/params/env.yaml`
2. **Fallback:** Parse motion name from folder name pattern
3. **Lookup:** Find NPZ in `app/datasets/processed/<motion_name>/`

## Development History

### Session Timeline (October 4, 2025):

**Initial Setup:**
- Moved files from `.cursor/` to `app/` for organization
- Created basic motion processing workflow

**Motion Processing Improvements:**
- Added timestamped run folders (YYYY-MM-DD_HH-MM-SS format)
- Implemented automatic NPZ/video copying
- Added video playback with autoplay/loop
- Created process_motion_local.py wrapper for WandB bypass

**Training Tab Development:**
- Added NPZ file dropdown for motion selection
- Created train_motion_local.py wrapper
- Fixed argument parsing (spaces vs equals signs)
- Added motion name to checkpoint folders

**Visualization Enhancements:**
- Auto-detection of task from checkpoint path
- Motion file resolution from env.yaml
- Embedded Viser iframe in dashboard
- Auto-loading when server is ready
- Smart timer that stops after iframe loads

**UI/UX Improvements:**
- Copy log buttons on all tabs
- Collapsible log accordions
- Live metrics with progress bars
- Server-side task validation
- Auto-refresh with visual feedback

## Known Limitations

1. **Single GPU Usage:** Training uses one GPU at a time (cuda:0)
   - Multi-GPU would require core mjlab modifications
   - Can run multiple training jobs manually on different GPUs

2. **Browser Caching:** Hard refresh (Ctrl+Shift+R) sometimes needed
   - Gradio's JavaScript can cache old event handlers
   - Server-side validation mitigates most issues

3. **Viser Loading Time:** Takes 10-15 seconds to initialize
   - Environment creation: ~5 seconds
   - Policy loading: ~3 seconds
   - Viser server startup: ~5 seconds

4. **WandB Warnings:** Still appear in logs but are harmless
   - Patching prevents crashes but not warnings
   - Can be safely ignored

## Future Improvements

Potential enhancements for future development:
- [ ] Multi-GPU training support
- [ ] Checkpoint comparison tool
- [ ] Motion blending/sequencing
- [ ] Export trained policies to ONNX
- [ ] Custom terrain generation UI
- [ ] Real robot deployment tools

## Support & Troubleshooting

**Dashboard won't start:**
```bash
pkill -f mjlab_gui.py
cd /home/mitch/Repositories/mjlab
uv run --with gradio python app/gui/mjlab_gui.py
```

**Visualization stuck:**
```bash
pkill -9 -f visualize_checkpoint.py
# Then restart from GUI
```

**Training won't start:**
- Check that NPZ file exists in app/datasets/processed/
- Verify CUDA is available: `nvidia-smi`
- Check logs for specific error messages

**Video won't render:**
- Ensure --render flag is set in GUI
- Check for moviepy in dependencies
- Verify disk space in /tmp and output folder

---

**Created:** October 4, 2025  
**Last Updated:** October 4, 2025  
**AI Generated:** Yes (Claude Sonnet 4.5 via Cursor)

