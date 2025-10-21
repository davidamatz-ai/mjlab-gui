# mjlab Installation Guide for New Machines

This guide will help you set up mjlab on a new computer from scratch.

## 📋 Prerequisites

### Required
- **Operating System**: Linux (Ubuntu 20.04+, Fedora, RHEL, etc.)
  - macOS: Limited support (CPU-only, not recommended for training)
  - Windows: Untested (WSL2 recommended)
- **Python**: 3.10, 3.11, 3.12, or 3.13
- **NVIDIA GPU**: Required for training
  - CUDA 12.4+ recommended (for optimal performance)
  - See [CUDA compatibility](https://github.com/google-deepmind/mujoco_warp/issues/101)
- **Storage**: ~100 GB free space recommended
  - Repository: ~86 GB (includes datasets)
  - Additional space for training outputs
- **RAM**: 16 GB minimum, 32 GB+ recommended
- **Git LFS**: Required for large binary files (STL meshes, models)

### Recommended
- **GPU**: NVIDIA RTX 3090 or better (24GB+ VRAM)
- **CPU**: 8+ cores for parallel environments
- **Internet**: Fast connection for initial LFS download (~70 MB of binary files)

---

## 🚀 Quick Start (Automated Setup)

For most Linux users, the automated setup script is the easiest option:

```bash
# 1. Clone the repository
git clone https://github.com/experientialtech/mjlab-gui.git
cd mjlab-gui

# 2. Run the automated setup script
./setup.sh
```

The script will:
- ✅ Check system requirements (GPU, CUDA version)
- ✅ Install Git LFS and download large files
- ✅ Install `uv` package manager (if not present)
- ✅ Install all Python dependencies
- ✅ Verify the installation

**If the script succeeds**, skip to the [Verification](#verification) section.

**If you encounter errors**, continue with the manual installation below.

---

## 🔧 Manual Installation (Step-by-Step)

### Step 1: Install System Dependencies

#### Ubuntu/Debian
```bash
# Update package list
sudo apt-get update

# Install Git LFS
sudo apt-get install -y git-lfs

# Install build essentials (for some Python packages)
sudo apt-get install -y build-essential python3-dev

# Initialize Git LFS
git lfs install
```

#### Fedora/RHEL
```bash
# Install Git LFS
sudo dnf install -y git-lfs

# Install build tools
sudo dnf groupinstall -y "Development Tools"
sudo dnf install -y python3-devel

# Initialize Git LFS
git lfs install
```

#### macOS
```bash
# Install Git LFS via Homebrew
brew install git-lfs

# Initialize Git LFS
git lfs install
```

### Step 2: Install NVIDIA Drivers and CUDA (if not already installed)

**Check current installation:**
```bash
nvidia-smi
```

If you see GPU information, you're good! If not:

#### Ubuntu/Debian
```bash
# Install NVIDIA drivers
sudo apt-get install -y nvidia-driver-550

# Reboot
sudo reboot

# Verify installation
nvidia-smi
```

For CUDA 12.4+, see: https://developer.nvidia.com/cuda-downloads

### Step 3: Clone the Repository

```bash
# Clone with Git LFS
git clone https://github.com/experientialtech/mjlab-gui.git
cd mjlab-gui

# Pull all LFS files (81 files, ~70 MB)
git lfs pull
```

**Note**: The first clone may take several minutes depending on your internet speed.

### Step 4: Install uv Package Manager

`uv` is a fast, modern Python package manager that replaces pip/poetry.

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Add to PATH (add to ~/.bashrc or ~/.zshrc to make permanent)
export PATH="$HOME/.cargo/bin:$PATH"

# Verify installation
uv --version
```

### Step 5: Install Python Dependencies

```bash
cd /path/to/mjlab-gui

# Install all dependencies (this may take 5-10 minutes)
uv sync
```

This will install:
- PyTorch (with CUDA support)
- MuJoCo and MuJoCo-Warp
- Warp (NVIDIA GPU acceleration)
- Gradio (for the web GUI)
- RSL-RL (reinforcement learning library)
- And all other dependencies from `pyproject.toml`

---

## ✅ Verification

### Test 1: Basic Import Test
```bash
uv run python -c "import mjlab; import mujoco; import torch; print('✓ Imports successful')"
```

### Test 2: CUDA Availability Test
```bash
uv run python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}')"
```

**Expected output:**
```
CUDA available: True
GPU count: 1  # or 2, depending on your system
```

### Test 3: Run Demo
```bash
uv run demo
```

You should see a 3D visualization window with a robot.

### Test 4: Launch Training Studio
```bash
uv run --with gradio python app/gui/mjlab_gui.py
```

Open your browser to http://localhost:7860 - you should see the Training Studio interface.

---

## 🔍 Troubleshooting

### Issue: "git-lfs: command not found"

**Solution**: Install Git LFS first:
```bash
# Ubuntu/Debian
sudo apt-get install git-lfs

# Fedora/RHEL
sudo dnf install git-lfs

# macOS
brew install git-lfs

# Then initialize
git lfs install
```

### Issue: "CUDA not available" but you have an NVIDIA GPU

**Check 1**: Verify NVIDIA drivers are installed
```bash
nvidia-smi
```

**Check 2**: Verify PyTorch was installed with CUDA support
```bash
uv run python -c "import torch; print(torch.version.cuda)"
```

**Solution**: If PyTorch doesn't have CUDA, reinstall:
```bash
# Remove existing installation
rm -rf .venv

# Reinstall with CUDA support
uv sync
```

### Issue: "Failed to pull LFS files"

**Check 1**: Verify Git LFS is installed
```bash
git lfs version
```

**Check 2**: Manually pull LFS files
```bash
git lfs fetch --all
git lfs checkout
```

**Check 3**: If behind a firewall, configure Git LFS:
```bash
git config lfs.concurrenttransfers 1
git lfs pull
```

### Issue: Repository is very large / slow to clone

The repository is ~86 GB due to the LAFAN1 dataset with motion data.

**Option 1**: Clone without LFS initially, then selectively pull:
```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/experientialtech/mjlab-gui.git
cd mjlab-gui
# Pull only essential files later
git lfs pull --include="app/datasets/LAFAN1_Retargeting_Dataset/robot_description/**"
```

**Option 2**: Use a faster internet connection or wait for the initial download.

### Issue: "uv sync" fails with dependency conflicts

**Solution 1**: Update uv to the latest version
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Solution 2**: Clear the cache and retry
```bash
rm -rf .venv
uv cache clean
uv sync
```

### Issue: Training is very slow or GPU is not utilized

**Check 1**: Verify GPU is being used
```bash
# Run this in another terminal while training
watch -n 1 nvidia-smi
```

**Check 2**: Verify CUDA version compatibility
```bash
nvidia-smi  # Check CUDA version
uv run python -c "import torch; print(f'PyTorch CUDA: {torch.version.cuda}')"
```

The CUDA versions should be compatible.

### Issue: "ImportError: libcuda.so.1: cannot open shared object file"

**Solution**: Add CUDA to library path (add to `~/.bashrc`):
```bash
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

### Issue: Port 7860 already in use

**Solution**: Kill existing process or use a different port:
```bash
# Kill existing process
pkill -f mjlab_gui.py

# Or use a different port
uv run --with gradio python app/gui/mjlab_gui.py --server-port 7861
```

---

## 🌐 Installing on Remote Servers

If you're installing on a remote server (e.g., cloud GPU instance):

### Enable SSH Port Forwarding

To access the web GUI from your local machine:

```bash
# On your local machine
ssh -L 7860:localhost:7860 -L 8080:localhost:8080 user@remote-server
```

Then:
- Training Studio: http://localhost:7860
- 3D Viewer (Viser): http://localhost:8080

### Headless Mode

For servers without displays, ensure `DISPLAY` is not set:
```bash
unset DISPLAY
```

The Viser viewer will run in headless mode automatically.

---

## 📦 What Gets Installed

### Python Packages (from pyproject.toml)
- `torch` - Deep learning framework (with CUDA support)
- `mujoco` - Physics simulation
- `mujoco-warp` - GPU-accelerated MuJoCo (from Git)
- `warp-lang` - NVIDIA GPU acceleration library
- `gymnasium` - RL environment standard
- `rsl-rl-lib` - RL training algorithms
- `viser` - 3D visualization
- `gradio` - Web GUI framework
- `wandb` - Experiment tracking (optional)
- `moviepy` - Video rendering
- `trimesh` - 3D mesh processing
- And more (see `pyproject.toml` for full list)

### Large Files (via Git LFS)
- 81 STL mesh files (~70 MB total)
- Robot model files (URDF, meshes)
- Pre-trained models (*.pt, *.onnx)

### Total Disk Usage
- Repository: ~86 GB
- Python packages: ~5-10 GB
- Training outputs: Variable (can be 10-100 GB depending on usage)

**Recommendation**: Have at least 150 GB free space.

---

## 🔄 Updating the Repository

To update to the latest version:

```bash
cd /path/to/mjlab-gui

# Pull latest code
git pull

# Pull updated LFS files
git lfs pull

# Update dependencies
uv sync
```

---

## 🚫 Uninstalling

To completely remove mjlab:

```bash
cd /path/to/mjlab-gui

# Remove virtual environment
rm -rf .venv

# Remove the repository
cd ..
rm -rf mjlab-gui
```

To also remove `uv`:
```bash
rm -rf ~/.cargo/bin/uv ~/.local/share/uv
```

---

## 💡 Tips for Multi-User Setups

If installing on a shared server:

1. **Each user should clone their own copy**:
   ```bash
   git clone https://github.com/experientialtech/mjlab-gui.git ~/mjlab-gui
   ```

2. **Each user gets their own virtual environment** (automatic with `uv sync`)

3. **Share the LAFAN1 dataset** (optional, to save space):
   ```bash
   # User 1: Original location
   ~/mjlab-gui/app/datasets/LAFAN1_Retargeting_Dataset/
   
   # User 2: Symlink to User 1's dataset
   ln -s /home/user1/mjlab-gui/app/datasets/LAFAN1_Retargeting_Dataset \
         ~/mjlab-gui/app/datasets/LAFAN1_Retargeting_Dataset
   ```

---

## 📖 Additional Resources

- **Main README**: [README.md](README.md) - Usage guide
- **Original mjlab**: [README.mjlab.md](README.mjlab.md) - Core framework docs
- **Installation Guide**: [docs/installation_guide.md](docs/installation_guide.md) - Original install guide
- **FAQ**: [docs/faq.md](docs/faq.md) - Common questions
- **Deployment**: [DEPLOYMENT.md](DEPLOYMENT.md) - Real robot deployment

---

## 🆘 Getting Help

If you're still having issues:

1. **Check the logs**: Look for error messages in the terminal
2. **Search existing issues**: https://github.com/experientialtech/mjlab-gui/issues
3. **Check upstream mjlab**: https://github.com/mujocolab/mjlab/issues
4. **Open a new issue**: Provide:
   - OS version (`uname -a`)
   - CUDA version (`nvidia-smi`)
   - Python version (`python --version`)
   - Error messages (full traceback)
   - Steps to reproduce

---

**Installation Date**: October 21, 2025  
**Last Updated**: October 21, 2025  
**Tested On**: Ubuntu 22.04 with CUDA 12.4

