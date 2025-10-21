# Spinkick Deployment Command

## Quick Start (From Workstation)

**One-line SSH command:**
```bash
sshpass -p 123 ssh -o StrictHostKeyChecking=no unitree@172.16.211.102 "cd ~/RoboJuDo && source ~/miniconda3/bin/activate robojudo && LD_LIBRARY_PATH=~/cyclonedds/install/lib python scripts/run_pipeline.py --config=g1_spinkick 2>&1 | tee ~/robojudo_spinkick.log"
```

## From Robot (SSH into it first)

**Step 1: SSH into robot**
```bash
ssh unitree@172.16.211.102
# Password: 123
```

**Step 2: Run deployment**
```bash
cd ~/RoboJuDo
source ~/miniconda3/bin/activate robojudo
LD_LIBRARY_PATH=~/cyclonedds/install/lib python scripts/run_pipeline.py --config=g1_spinkick
```

## Robot Operation

1. **Boot robot in debug mode** (hold L2+R2 during power-on)
2. **Wait for prepare_done** (~20 seconds, 1000 steps)
3. **Press START** - Robot enters locomotion mode (Policy 0)
4. **Press Y** - Switch to spinkick (Policy 1)
5. **Press X** - Start motion playback
6. **Press B** - Pause motion playback
7. **Press A** - Emergency stop

## Controller Mappings

- **A:** [SHUTDOWN] - Emergency stop
- **Y:** [POLICY_TOGGLE] - Switch between Policy 0 ↔ Policy 1
- **X:** [MOTION_FADE_IN] - Start motion (Speed: 1.0)
- **B:** [MOTION_FADE_OUT] - Pause motion (Speed: 0.0)

## Robot Details

- **IP:** 172.16.211.102
- **User:** unitree
- **Password:** 123
- **Config:** g1_spinkick
- **Motion:** 857 frames, auto-loops
- **Control Loop:** 50 Hz
