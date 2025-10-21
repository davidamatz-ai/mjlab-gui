# Deployment Guide

This guide will help you deploy the mjlab Training Studio on a new computer.

## Prerequisites

### Hardware Requirements
- **GPU**: NVIDIA GPU with CUDA support (recommended: RTX 3090 or better)
- **RAM**: 32GB+ recommended
- **Storage**: 100GB+ free space
- **OS**: Ubuntu 20.04+ or similar Linux distribution

### Software Requirements
- **Python**: 3.10 or 3.11
- **CUDA**: 11.8 or 12.x
- **Git**: 2.x with Git LFS support (optional)
- **UV**: Python package manager (recommended) or pip

## Installation Steps

### 1. Clone the Repository

```bash
# Clone with submodules
git clone --recursive https://github.com/experientialtech/mjlab-gui.git
cd mjlab-gui

# If you already cloned without --recursive, initialize submodules:
git submodule update --init --recursive
```

### 2. Install UV Package Manager (Recommended)

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Reload shell or run:
source $HOME/.cargo/env
```

### 3. Install System Dependencies

```bash
# Install CUDA (if not already installed)
# Follow NVIDIA's official installation guide for your system

# Install system libraries
sudo apt-get update
sudo apt-get install -y \
    build-essential \
    cmake \
    git \
    libgl1-mesa-dev \
    libglu1-mesa-dev \
    libxrandr-dev \
    libxinerama-dev \
    libxcursor-dev \
    libxi-dev \
    ninja-build

# For robot deployment (optional)
sudo apt-get install -y sshpass nmap
```

### 4. Install CycloneDDS (for robot deployment)

```bash
# Only required if deploying to physical robots
cd ~
git clone https://github.com/eclipse-cyclonedds/cyclonedds.git
cd cyclonedds
mkdir build install
cd build
cmake -G Ninja -DCMAKE_INSTALL_PREFIX=~/cyclonedds/install ..
ninja install
```

### 5. Set Up Python Environment

#### Option A: Using UV (Recommended)

```bash
cd /path/to/mjlab-gui

# Create virtual environment with UV
uv venv .venv

# Activate environment
source .venv/bin/activate

# Install dependencies
uv pip install -e .
```

#### Option B: Using pip

```bash
cd /path/to/mjlab-gui

# Create virtual environment
python3 -m venv .venv

# Activate environment
source .venv/bin/activate

# Install dependencies
pip install -e .
```

### 6. Install RoboJuDo Dependencies (for robot deployment)

```bash
cd external/RoboJuDo

# Create separate virtual environment for RoboJuDo
python3.10 -m venv .venv_robot
source .venv_robot/bin/activate

# Install dependencies
pip install -e .

# Deactivate and return to main environment
deactivate
cd ../..
source .venv/bin/activate
```

## Verify Installation

### Test Basic Functionality

```bash
# Test imports
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import mujoco; print(f'MuJoCo: {mujoco.__version__}')"
```

### Launch the GUI

```bash
cd /path/to/mjlab-gui
source .venv/bin/activate
python app/gui/mjlab_gui.py
```

The GUI should be accessible at http://localhost:7860

## Dataset Information

### LAFAN1 Retargeted Dataset

The repository includes the LAFAN1 retargeted motion dataset:
- **Location**: `app/datasets/LAFAN1_Retargeting_Dataset/`
- **Size**: ~300MB
- **Motions**: 120 CSV files for 3 robot types (G1, H1, H1_2)
- **Categories**: dance, walk, run, sprint, jumps, fight, fall-and-get-up

#### Available Motions

The dataset is organized by robot type:
- `g1/` - Unitree G1 (29 DOF)
- `h1/` - Unitree H1 (19 DOF)
- `h1_2/` - Unitree H1.2 (21 DOF)

Each directory contains CSV files with motion data in the format:
```
<motion_category><number>_subject<number>.csv
```

For example: `dance2_subject5.csv`, `walk1_subject2.csv`

### Using the Dataset

The GUI provides a built-in dataset browser:
1. Launch the GUI
2. Go to "Motion Imitation" → "Step 1: Dataset Browser"
3. Select robot type and browse available motions
4. Click on a motion to preview it
5. Process the motion for training

## Environment Variables

For robot deployment, you may need to set these environment variables:

```bash
# Add to your ~/.bashrc or session
export PYTHONPATH=/path/to/mjlab-gui/external/RoboJuDo:$PYTHONPATH
export LD_LIBRARY_PATH=~/cyclonedds/install/lib:$LD_LIBRARY_PATH
export PYTHONUNBUFFERED=1
```

## Configuration

### GPU Selection

By default, the GUI uses `cuda:0`. To change this:
1. Launch the GUI
2. Click the "Global Settings" tab
3. Select your desired GPU from the dropdown

### Training Presets

The GUI includes several training presets:
- **Quick** (~30 minutes) - For testing
- **Standard** (~2-3 hours) - Good results
- **Full** (~8+ hours) - Best quality

## Troubleshooting

### CUDA Out of Memory

If you encounter CUDA OOM errors:
- Reduce the number of parallel environments (default: 1024 → try 512 or 256)
- Close other GPU-intensive applications
- Use a smaller batch size

### Missing Dependencies

If you see import errors:
```bash
# Reinstall the package in editable mode
pip install -e .

# Or install specific missing packages
pip install <package_name>
```

### Submodule Issues

If the RoboJuDo submodule is not properly initialized:
```bash
git submodule update --init --recursive
```

### GUI Won't Start

```bash
# Kill any existing instances
pkill -f mjlab_gui.py

# Restart
python app/gui/mjlab_gui.py
```

## Network Configuration for Robot Deployment

### Static IP Setup

For deploying to Unitree robots, you'll need to configure a static IP:

```bash
# Flush existing configuration
sudo ip addr flush dev <your_interface>

# Add static IP (robot is usually at 192.168.123.10)
sudo ip addr add 192.168.123.100/24 dev <your_interface>

# Bring interface up
sudo ip link set <your_interface> up

# Kill DHCP client
sudo dhclient -r <your_interface>
```

### Test Robot Connection

```bash
# Ping the robot
ping 192.168.123.10

# SSH into robot (default password: 123)
sshpass -p 123 ssh unitree@192.168.123.10
```

## Directory Structure

```
mjlab-gui/
├── app/                              # Application layer
│   ├── gui/mjlab_gui.py             # Main Gradio GUI
│   ├── scripts/                      # Wrapper scripts
│   └── datasets/
│       ├── LAFAN1_Retargeting_Dataset/  # Motion dataset (300MB)
│       └── processed/                # Your processed motions
├── external/
│   └── RoboJuDo/                    # Robot deployment submodule
├── logs/                             # Training checkpoints (gitignored)
├── videos/                           # Rendered videos (gitignored)
├── wandb/                            # WandB logs (gitignored)
├── .venv/                            # Python virtual environment (gitignored)
├── README.md                         # Main documentation
└── DEPLOYMENT.md                     # This file
```

## Quick Start After Installation

### 1. Train a Walking Robot (30 minutes)

```bash
# Launch GUI
python app/gui/mjlab_gui.py

# In browser:
# 1. Go to "Velocity Tracking" tab
# 2. Click "Quick" preset
# 3. Click "Start Training"
# 4. Wait ~30 minutes
# 5. Go to "Test & Visualize" tab
# 6. Click "Start Visualization"
```

### 2. Motion Imitation (4-5 hours)

```bash
# In GUI:
# 1. Go to "Motion Imitation" → "Step 1"
# 2. Select a motion from the browser (e.g., dance2_subject5)
# 3. Click "Process Motion"
# 4. Go to "Step 2"
# 5. Select the processed motion NPZ file
# 6. Click "Start Imitation Training"
# 7. Wait ~4 hours
# 8. Go to "Test & Visualize" tab
# 9. Visualize your trained robot!
```

## Additional Resources

- **Main README**: See `README.md` for feature overview
- **Original mjlab docs**: See `README.mjlab.md`
- **Session notes**: See `.claude/` directory for development context
- **Spinkick deployment**: See `SPINKICK_DEPLOYMENT_LOG.md`

## Support

For issues:
1. Check the collapsible logs in the GUI
2. Review this deployment guide
3. Check `.claude/` directory for troubleshooting tips
4. Open an issue on GitHub

## License

See `LICENSE` for the mjlab core library license.

The GUI and application layer were AI-generated and should be reviewed before production use.
