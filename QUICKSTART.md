# mjlab Quick Start Guide

Get up and running in 5 minutes!

## Prerequisites Checklist

- [ ] Linux system (Ubuntu recommended)
- [ ] NVIDIA GPU with 8GB+ VRAM
- [ ] CUDA 12.0+ installed
- [ ] 100 GB free disk space
- [ ] Internet connection (for initial setup)

Not sure? See [SYSTEM_REQUIREMENTS.md](SYSTEM_REQUIREMENTS.md)

---

## Installation (Choose One)

### Option 1: Automated Setup (Recommended)

```bash
# Clone
git clone https://github.com/experientialtech/mjlab-gui.git
cd mjlab-gui

# Run setup script
./setup.sh
```

Done! Skip to [First Run](#first-run).

### Option 2: Manual Setup

```bash
# Install Git LFS
sudo apt-get install git-lfs
git lfs install

# Clone
git clone https://github.com/experientialtech/mjlab-gui.git
cd mjlab-gui
git lfs pull

# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.cargo/bin:$PATH"

# Install dependencies
uv sync
```

Problems? See [INSTALL.md](INSTALL.md)

---

## First Run

### Launch Training Studio (Recommended for Beginners)

```bash
uv run --with gradio python app/gui/mjlab_gui.py
```

**Open browser**: http://localhost:7860

🎉 You're ready to train robots!

### Or Run Demo (Test Installation)

```bash
uv run demo
```

Should see a 3D robot visualization.

---

## Your First Training (30 Minutes)

1. **Go to**: http://localhost:7860
2. **Click**: "Velocity Tracking" tab
3. **Click**: "⚡ Quick" preset
4. **Click**: "Start Training"
5. **Wait**: ~30 minutes
6. **Click**: "Test & Visualize" tab → "Start Visualization"
7. **Watch**: Your robot walk in 3D! 🤖

---

## Common Commands

### Training from Command Line

```bash
# Velocity tracking
uv run train velocity --task g1 --num-envs 1024 --max-iterations 15000

# Motion imitation
uv run train tracking --task g1 --motion-file path/to/motion.npz --max-iterations 30000
```

### Visualization

```bash
# Visualize checkpoint
uv run play --checkpoint logs/rsl_rl/g1_velocity/latest/model_15000.pt
```

### Help

```bash
# Command help
uv run train --help

# Training presets
uv run train velocity --help
```

---

## Project Structure

```
mjlab-gui/
├── app/
│   ├── gui/
│   │   └── mjlab_gui.py          # Training Studio (web UI)
│   ├── datasets/
│   │   └── LAFAN1_*/             # 496 pre-made motions
│   └── scripts/                  # Wrapper scripts
├── src/mjlab/                    # Core library
├── logs/                         # Training outputs
│   └── rsl_rl/
│       ├── g1_velocity/          # Velocity tracking checkpoints
│       └── g1_tracking/          # Motion imitation checkpoints
├── README.md                     # Main documentation
├── INSTALL.md                    # Detailed install guide
├── SYSTEM_REQUIREMENTS.md        # Hardware requirements
└── setup.sh                      # Automated setup script
```

---

## Training Presets

| Preset | Time | Quality | Iterations | Use Case |
|--------|------|---------|------------|----------|
| **Quick** ⚡ | 30 min | Testing | 5,000 | Test setup, quick iteration |
| **Standard** 📊 | 2 hours | Good | 15,000 | Development, demos |
| **Full** 🔬 | 8+ hours | Best | 30,000+ | Production, publication |

Adjust based on your GPU and time budget.

---

## Troubleshooting

### "CUDA not available"
```bash
# Check GPU
nvidia-smi

# Check PyTorch CUDA
uv run python -c "import torch; print(torch.cuda.is_available())"
```

### "Git LFS files not found"
```bash
git lfs install
git lfs pull
```

### "Port 7860 already in use"
```bash
pkill -f mjlab_gui.py
# Or use different port
uv run --with gradio python app/gui/mjlab_gui.py --server-port 7861
```

### Training is slow
- Reduce `num_envs`: Try 512 or 256 instead of 1024
- Check GPU utilization: `nvidia-smi`
- Ensure CUDA is being used (see above)

More help: [INSTALL.md](INSTALL.md) or open an issue.

---

## Next Steps

### Learn More
- 📖 [Full README](README.md) - Complete feature guide
- 🔧 [Installation Guide](INSTALL.md) - Detailed setup instructions
- 💻 [System Requirements](SYSTEM_REQUIREMENTS.md) - Hardware specs
- ❓ [FAQ](docs/faq.md) - Common questions

### Try These
1. **Motion Imitation**: Train robot to perform custom motions
   - GUI: "Motion Imitation" tab
   - Browse 496 LAFAN1 motions (dance, sports, etc.)
   - Process → Train → Visualize

2. **Custom Motions**: Import your own CSV motion files
   - Format: 29 joints × N frames
   - See README for joint names

3. **Advanced Training**: Tune hyperparameters
   - Learning rate, batch size, reward weights
   - See `docs/` for advanced guides

4. **Real Robot Deployment**: Deploy to physical Unitree robots
   - See [DEPLOYMENT.md](DEPLOYMENT.md)

---

## Resources

- **GitHub**: https://github.com/experientialtech/mjlab-gui
- **Upstream mjlab**: https://github.com/mujocolab/mjlab
- **Issues**: https://github.com/experientialtech/mjlab-gui/issues
- **MuJoCo**: https://mujoco.org/
- **Gradio**: https://gradio.app/

---

## Quick Links

| Task | Link |
|------|------|
| Launch GUI | `uv run --with gradio python app/gui/mjlab_gui.py` |
| Run demo | `uv run demo` |
| Train velocity | `uv run train velocity --task g1` |
| Train motion | `uv run train tracking --task g1 --motion-file <file>` |
| Visualize | `uv run play --checkpoint <checkpoint>` |
| Help | `uv run train --help` |

---

**Estimated Setup Time**: 10-30 minutes (depending on internet speed)  
**First Training Time**: 30 minutes (Quick preset)  
**Difficulty**: Beginner-friendly with GUI, Advanced with CLI

🚀 **Ready? Run `./setup.sh` now!**

