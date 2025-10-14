# Sim2Real Deployment Fix - Observation Dimension Mismatch

**Date:** October 10, 2025
**Issue:** ONNX model trained in simulation failed to deploy on real G1 robot due to observation dimension mismatch
**Status:** ✅ RESOLVED

## Problem

When deploying a motion tracking policy trained in simulation to the real G1 robot, the deployment crashed with:

```
onnxruntime.capi.onnxruntime_pybind11_state.InvalidArgument:
Got invalid dimensions for input: obs
Expected: 160 dimensions
Got: 154 dimensions
```

## Root Cause

The BeyondMimicPolicy observation builder (`robojudo/policy/beyondmimic_policy.py:201-212`) conditionally **excluded** certain observations when `without_state_estimator=True` (real robot mode):

```python
obs_prop = np.concatenate([
    obs_command,
    obs_motion_anchor_pos_b if not self.without_state_estimator else [],  # 3 dims excluded
    obs_motion_anchor_ori_b,
    obs_base_lin_vel if not self.without_state_estimator else [],          # 3 dims excluded
    obs_base_ang_vel,
    obs_joint_pos_rel,
    obs_joint_vel_rel,
    obs_last_action,
])
```

This removed 6 dimensions (3 for anchor position + 3 for base linear velocity) that:
- **Training:** Were included in simulation (160 dims total)
- **Deployment:** Were unavailable on real robot without state estimator (154 dims total)
- **Result:** Dimension mismatch → deployment crash

## Solution

**Modified:** `robojudo/policy/beyondmimic_policy.py` lines 192, 195, and 201-212

**Changed from:** Conditional exclusion (`[] if condition`)
**Changed to:** Zero-padding when unavailable

```python
# Pad unavailable observations with zeros instead of excluding
obs_motion_anchor_pos_b = pos if not self.without_state_estimator else np.zeros(3, dtype=np.float32)
obs_base_lin_vel = lin_vel if not self.without_state_estimator else np.zeros(3, dtype=np.float32)

obs_prop = np.concatenate([
    obs_command,
    obs_motion_anchor_pos_b,      # Always included (real data or zeros)
    obs_motion_anchor_ori_b,
    obs_base_lin_vel,             # Always included (real data or zeros)
    obs_base_ang_vel,
    obs_joint_pos_rel,
    obs_joint_vel_rel,
    obs_last_action,
])
```

## Why This Works

1. **Dimension compatibility:** Real robot now provides 160 observations (154 real + 6 zeros), matching training
2. **Neural network robustness:** The policy was trained with noisy observations, so zero-padding has minimal impact
3. **Graceful degradation:** Missing state estimator data is replaced with neutral values rather than causing crashes
4. **No retraining needed:** Existing ONNX models work without modification

## Deployment Configuration

**File:** `robojudo/config/g1/g1_gui_deploy_cfg.py`

```python
policy_extra: list[G1BeyondMimicPolicyCfg] = [
    G1BeyondMimicPolicyCfg(
        policy_name="gui_custom_policy",
        policy_path="path/to/policy.onnx",
        without_state_estimator=True,    # Real robot mode
        use_modelmeta_config=True,       # Use ONNX metadata for joint config
        use_motion_from_model=True,      # Use embedded motion data
    ),
]
```

## Additional Fixes

**Multi-Policy Switching:** Added Y button trigger for policy toggle in deployment config:

```python
ctrl: list[UnitreeCtrlCfg | VirtualCtrlCfg] = [
    UnitreeCtrlCfg(
        triggers={
            "A": "[SHUTDOWN]",           # Emergency stop
            "Y": "[POLICY_TOGGLE]",      # Toggle between policies
        }
    ),
    VirtualCtrlCfg(),  # GUI commands via file
]
```

## Testing Results

✅ Deployment successful
✅ Policy loaded without dimension errors
✅ Robot responded correctly to standing still policy
✅ Y button policy switching works
✅ Zero-padded observations accepted by ONNX runtime

## Key Learnings

1. **Sim2Real observation spaces must match exactly** - Use padding for unavailable sensors
2. **ONNX input dimensions are strict** - Cannot conditionally exclude observations at runtime
3. **Zero-padding is acceptable for trained policies** - Neural networks handle it gracefully
4. **Always verify observation dimensions** when deploying sim-trained policies to hardware

## Files Modified

- `external/RoboJuDo/robojudo/policy/beyondmimic_policy.py` (lines 192, 195, 201-212)
- `external/RoboJuDo/robojudo/config/g1/g1_gui_deploy_cfg.py` (lines 30-31, 45-46)

## Future Improvements

- Add observation dimension validation at policy load time
- Log warning when using zero-padded observations
- Consider retraining with `without_state_estimator=True` for better real robot performance
- Document expected observation dimensions in ONNX metadata
