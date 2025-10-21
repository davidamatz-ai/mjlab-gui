# Multi-Policy Deployment - Quick Reference
**Date:** October 15, 2025
**Status:** ✅ WORKING

## 3 Critical Fixes

### 1. Frame Drop Threshold (run_pipeline.py:58)
```python
# Changed from 0.2s to 0.5s to allow policy switching
if time_diff < -0.5:  # Was: if time_diff < -0.2:
    logger.critical("Exiting due to excessive frame drop")
```

### 2. Observation Zero-Padding (beyondmimic_policy.py:192,195)
```python
# Line 192:
obs_motion_anchor_pos_b = pos if not self.without_state_estimator else np.zeros(3, dtype=np.float32)

# Line 195:
obs_base_lin_vel = lin_vel if not self.without_state_estimator else np.zeros(3, dtype=np.float32)
```

### 3. UnitreeCppEnv Config (g1_stand_cfg.py)
```python
env: G1RealEnvCfg = G1RealEnvCfg(
    env_type="UnitreeCppEnv",  # C++ for speed (not UnitreeEnv)
    odometry_type="DUMMY",      # No sport service needed
    unitree=UnitreeEnvCfg.UnitreeCfg(
        net_if="eth0",
        robot="g1",
        msg_type="hg",
    ),
)
```

## Quick Deploy

### Robot (SSH)
```bash
ssh unitree@172.16.211.102  # Password: 123
cd ~/RoboJuDo
source ~/miniconda3/bin/activate robojudo
LD_LIBRARY_PATH=~/cyclonedds/install/lib python scripts/run_pipeline.py --config=g1_stand
```

### Operation
1. **L2+R2** (hold during boot) - Debug mode
2. **START** - Begin operation
3. **Y** - Toggle Locomotion ↔ Standing
4. **X** - Play motion
5. **B** - Pause motion
6. **A** - Emergency stop

## Results
- ✅ 50Hz control loop (was 20-40Hz)
- ✅ Policy switching works
- ✅ No observation errors
- ✅ No frame drop crashes

## Files Changed
**Robot:** `~/RoboJuDo/`
- `scripts/run_pipeline.py:58`
- `robojudo/policy/beyondmimic_policy.py:192,195`
- `robojudo/config/g1/g1_stand_cfg.py` (new)
- `robojudo/config/g1/__init__.py` (added import)

**See:** `.claude/ROBOT_DEPLOYMENT_FIXES.md` for full details
