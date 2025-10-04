# mjlab Training GUI - Local Edition

**Location**: `/mjlab_gui.py` (project root)

## Quick Start

```bash
# From project root
uv run --with gradio python mjlab_gui.py
```

Then open **http://localhost:7860** in your browser.

## Features

### 🚀 Training Tab
- Train velocity tracking policies (walk, run, turn, strafe)
- Configure all PPO hyperparameters
- Real-time log streaming
- Saves checkpoints locally
- **Uses TensorBoard** (not WandB)

### 🎮 Visualization Tab
- Browse local checkpoints
- Load and visualize trained policies
- Viser 3D web viewer or native MuJoCo viewer
- Watch robot perform learned behaviors

### 📊 TensorBoard Integration
- Built-in TensorBoard launcher
- View training metrics at http://localhost:6006
- All data stays local (no cloud)

## Advantages Over WandB Version

✅ **No account needed** - Works immediately  
✅ **No permission issues** - Full control  
✅ **Works offline** - No internet required  
✅ **All data local** - Complete privacy  
✅ **Simpler setup** - Just run and go  

## Workflow

```
1. Training Tab → Configure & Start Training
2. TensorBoard → Monitor progress (localhost:6006)
3. Visualization Tab → Select checkpoint & View
4. Browser → Watch robot at localhost:8080
```

## What Gets Saved

**Location**: `logs/rsl_rl/[experiment]/[timestamp]/`

- `model_*.pt` - Checkpoints (every N iterations)
- `events.out.tfevents.*` - TensorBoard metrics
- `params/*.yaml` - Configuration files
- `git/mjlab.diff` - Code version

## Requirements

- Gradio: Auto-installed with `--with gradio`
- TensorBoard: Already included in mjlab
- No WandB account needed!

## Implementation

**Lines**: ~400 lines  
**Dependencies**: gradio, tensorboard (both auto-handled)  
**Integration**: Calls mjlab scripts via subprocess  
**Data**: 100% local
