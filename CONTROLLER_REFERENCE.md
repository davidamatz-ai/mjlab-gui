# G1 Robot Controller Reference
**Last Updated:** October 10, 2025
**Configuration:** `external/RoboJuDo/robojudo/config/g1/g1_gui_deploy_cfg.py`

## Physical Unitree Remote Control

### Button Layout
```
        L2    L1              R1    R2
         ◯    ◯              ◯    ◯

    Left Stick          Right Stick
        ⬆                   ⬆
      ⬅ ⬇ ➡               ⬅ ⬇ ➡


        SELECT  START
          ◯      ◯

            Y (🔼)
        X (◀)   B (▶)
            A (🔽)
```

### Button Functions (Active Configuration)

| Button | Command | Function | When to Use |
|--------|---------|----------|-------------|
| **A** | `[SHUTDOWN]` | **Emergency Stop** | Robot malfunction, unsafe behavior |
| **Y** | `[POLICY_TOGGLE]` | **Toggle Policy** | Switch: Walking ↔ Custom Motion |
| **X** | `[MOTION_FADE_IN]` | **Start Motion** | Begin custom motion playback |
| **B** | `[MOTION_FADE_OUT]` | **Stop Motion** | Pause custom motion playback |
| **START** | System Start | Begin Operation | After prepare_done (1000 frames) |
| **L2+R2** | Debug Mode | Enable Commands | Hold during robot boot |

### Joystick Functions

#### Left Stick (Locomotion Mode Only)
- **Forward/Back**: Walk speed (-1.0 to +1.0 m/s)
- **Left/Right**: Strafe speed (-0.5 to +0.5 m/s)

#### Right Stick (Locomotion Mode Only)
- **Left/Right**: Turn speed (-1.0 to +1.0 rad/s)

**Note:** Joysticks are **only active in Locomotion Mode** (Policy 0). Custom policies control all joints directly.

---

## Policy System

### Multi-Policy Architecture

The deployment uses `RlMultiPolicyPipeline` which supports multiple policies simultaneously:

**Policy 0 (Default):** UnitreePolicy - Velocity tracking locomotion
- Walking, running, strafing, turning
- Controlled by left/right sticks
- Safe fallback mode

**Policy 1+ (Custom):** BeyondMimicPolicy - Motion imitation
- Plays back trained motion sequences
- Controlled by X/B buttons (play/pause)
- Automatically loops if enabled

### Switching Between Policies

**Method 1: Y Button (Recommended)**
```
Press Y → Toggles between Policy 0 and Policy 1
```

**Method 2: GUI Commands**
```json
// Switch to specific policy
{"command": "[POLICY_SWITCH],0", "timestamp": 1728600000.123}  // Locomotion
{"command": "[POLICY_SWITCH],1", "timestamp": 1728600000.124}  // Custom

// Toggle (same as Y button)
{"command": "[POLICY_TOGGLE]", "timestamp": 1728600000.125}
```

**Method 3: GUI Buttons (via Dashboard)**
- Click "Locomotion Mode" → Switch to Policy 0
- Click "Custom Policy Mode" → Switch to Policy 1

---

## Motion Control Commands

### Available Commands

| Command | Trigger | Function | Target |
|---------|---------|----------|--------|
| `[SHUTDOWN]` | A button | Emergency stop (damping mode) | All policies |
| `[POLICY_TOGGLE]` | Y button | Toggle between policies | System |
| `[POLICY_SWITCH],<N>` | GUI | Switch to specific policy N | System |
| `[MOTION_RESET]` | GUI | Reset motion to frame 0 | BeyondMimicPolicy |
| `[MOTION_FADE_IN]` | X button | Start/resume motion (speed=1.0) | BeyondMimicPolicy |
| `[MOTION_FADE_OUT]` | B button | Pause motion (speed=0.0) | BeyondMimicPolicy |

### Command File Format

**Location:** `/tmp/robojudo_gui_commands.json`

**Format:**
```json
{
    "command": "[MOTION_FADE_IN]",
    "timestamp": 1728600000.123
}
```

**Implementation:** `external/RoboJuDo/robojudo/controller/virtual_ctrl.py`

Commands are read every control loop (~50Hz) and queued as button events.

---

## Deployment Startup Sequence

### Complete Workflow

```
1. SSH/Ethernet Connection
   └─ Robot at 192.168.123.164
   └─ Workstation at 192.168.123.51

2. Put Robot in Debug Mode
   └─ Hold L2+R2 on remote
   └─ Power on robot
   └─ Wait for blue LED

3. Start Deployment
   └─ Run: python3 scripts/run_pipeline.py --config=g1_gui_deploy
   └─ Policies load (UnitreePolicy + BeyondMimicPolicy)
   └─ Motion length detected from ONNX metadata

4. Preparation Phase (Auto)
   └─ Frame count: 0 → 999 (~20 seconds)
   └─ Robot moves to default position
   └─ Message: "prepare_done"

5. Ready State
   └─ Press START button on remote
   └─ Robot enters Locomotion Mode (Policy 0)
   └─ Can now switch policies and control motion

6. Operation
   └─ Press Y → Switch to Custom Policy (Policy 1)
   └─ Press X → Start dance motion
   └─ Motion plays and loops automatically
   └─ Press B → Pause motion
   └─ Press Y → Back to Locomotion Mode
```

### Timing

| Phase | Duration | Notes |
|-------|----------|-------|
| Debug Mode | 5-10 sec | Must hold L2+R2 during boot |
| Deployment Init | 3-5 sec | Loading policies, connecting |
| Preparation | ~20 sec | 1000 frames @ 50Hz |
| Policy Switch | Instant | No interruption to control |
| Motion Fade In/Out | Instant | Sets play speed to 1.0 or 0.0 |

---

## Configuration Files

### Main Deployment Config

**File:** `external/RoboJuDo/robojudo/config/g1/g1_gui_deploy_cfg.py`

```python
ctrl: list[UnitreeCtrlCfg | VirtualCtrlCfg] = [
    UnitreeCtrlCfg(
        triggers={
            "A": "[SHUTDOWN]",         # Emergency stop
            "Y": "[POLICY_TOGGLE]",    # Toggle between policies
            "X": "[MOTION_FADE_IN]",   # Start motion playback
            "B": "[MOTION_FADE_OUT]",  # Stop motion playback
        }
    ),
    VirtualCtrlCfg(),  # GUI commands via file
]

policy: G1UnitreePolicyCfg = G1UnitreePolicyCfg()  # Policy 0: Locomotion

policy_extra: list[G1BeyondMimicPolicyCfg] = [
    G1BeyondMimicPolicyCfg(
        policy_name="dance2_subject1_12500",      # Policy 1
        without_state_estimator=True,
        use_modelmeta_config=True,
        use_motion_from_model=True,
    ),
]
```

### Virtual Controller

**File:** `external/RoboJuDo/robojudo/controller/virtual_ctrl.py`

Implements programmatic control via `/tmp/robojudo_gui_commands.json`:
- Reads commands every control loop
- Queues as button events
- Processes via same trigger system as physical remote
- Allows GUI/script control without modifying robot code

---

## Motion Playback

### BeyondMimicPolicy Behavior

**Frame Management:**
```python
self.timestep: float = 0.0            # Current frame
self.play_speed: float = 0.0          # 0.0 = paused, 1.0 = playing
self.motion_length: int = 857         # From ONNX metadata
self.max_timestep: int = -1           # -1 = auto-loop
```

**Update Loop (50Hz):**
```python
# Each control step:
self.timestep += 1 * self.play_speed

# Auto-loop when max_timestep == -1:
if self.timestep >= self.motion_length:
    self.timestep = self.cfg_policy.start_timestep  # Default: 0
```

### Motion Commands

**Play:**
```python
[MOTION_FADE_IN] → self.play_speed = 1.0
```

**Pause:**
```python
[MOTION_FADE_OUT] → self.play_speed = 0.0
```

**Reset:**
```python
[MOTION_RESET] → self.timestep = self.cfg_policy.start_timestep
```

**Example Timeline:**
```
Frame:    0 ... 856 → 0 ... 856 → 0 ... (loops)
Command:  [FADE_IN]  (playing) [FADE_OUT] (paused @ 345)
Speed:    1.0        1.0        0.0
```

---

## Troubleshooting

### Common Issues

#### 1. Buttons Not Working
**Symptoms:** Pressing Y/X/B has no effect

**Solutions:**
- Verify robot is in debug mode (L2+R2 during boot)
- Check deployment logs for trigger messages
- Confirm "prepare_done" message appeared
- Press START button if not yet pressed
- Verify button mapping in config file

#### 2. Y Button Toggles But Custom Policy Doesn't Play
**Symptoms:** Policy switches but robot doesn't move

**Solution:** Press **X button** to start motion playback after switching to custom policy

#### 3. Motion Plays Once Then Stops
**Symptoms:** Motion doesn't loop

**Solutions:**
- Check `max_timestep` in policy config (-1 for auto-loop)
- Verify `motion_length` was detected in ONNX metadata
- Review deployment logs for loop messages

#### 4. Robot Moves Erratically After Policy Switch
**Symptoms:** Jerky motion, unstable behavior

**Solutions:**
- Switch back to Locomotion Mode (press Y)
- Check policy was trained with correct observation space (160 dims)
- Verify zero-padding fix in beyondmimic_policy.py
- Test policy in simulation first

---

## Safety Guidelines

### Emergency Stop Procedures

**Level 1: A Button (Recommended)**
- Press A button on remote
- Robot enters damping mode (soft joints)
- Can recover by pressing START again

**Level 2: Kill Deployment**
- Ctrl+C in deployment terminal
- Robot loses connection and dampens
- Requires redeployment to resume

**Level 3: Power Off**
- Hold power button on robot
- Complete shutdown
- Requires full reboot

### Pre-Operation Checklist

- [ ] Robot on soft surface or padded area
- [ ] Clear space around robot (2+ meters)
- [ ] Battery charged (>50%)
- [ ] Remote control functional and in hand
- [ ] Emergency stop procedure understood (A button)
- [ ] Ethernet cable secure (wired deployment)
- [ ] Deployment shows "prepare_done" message
- [ ] START button pressed on remote

### Safe Testing Workflow

1. **Start in Locomotion Mode** (default after START)
   - Test basic walking with joysticks
   - Verify robot responds to commands
   - Practice emergency stop (A button)

2. **Switch to Custom Policy** (press Y)
   - Robot should smoothly transition
   - Initially paused (speed=0.0)

3. **Test Motion Playback** (press X)
   - Motion should start smoothly
   - Verify auto-looping works
   - Test pause (B button)

4. **Return to Safe Mode** (press Y)
   - Switch back to Locomotion
   - Confirm joystick control restored

---

## Advanced Configuration

### Adding More Policies

```python
policy_extra: list[G1BeyondMimicPolicyCfg] = [
    G1BeyondMimicPolicyCfg(
        policy_name="dance2_subject1_12500",  # Policy 1
        without_state_estimator=True,
        use_modelmeta_config=True,
        use_motion_from_model=True,
    ),
    G1BeyondMimicPolicyCfg(
        policy_name="fight1_subject3_10000",   # Policy 2
        without_state_estimator=True,
        use_modelmeta_config=True,
        use_motion_from_model=True,
    ),
]
```

**Switching:**
```json
{"command": "[POLICY_SWITCH],2", "timestamp": 1728600000}  // Switch to fight motion
```

**Note:** Y button only toggles between Policy 0 and Policy 1. Use GUI commands for Policy 2+.

### Custom Button Mappings

**Add more buttons:**
```python
triggers={
    "A": "[SHUTDOWN]",
    "Y": "[POLICY_TOGGLE]",
    "X": "[MOTION_FADE_IN]",
    "B": "[MOTION_FADE_OUT]",
    "SELECT": "[MOTION_RESET]",      # NEW: Reset motion
    "L1": "[POLICY_SWITCH],1",       # NEW: Direct to custom
    "R1": "[POLICY_SWITCH],0",       # NEW: Direct to locomotion
}
```

**Available buttons:** A, B, X, Y, L1, L2, R1, R2, SELECT, START

---

## Performance Metrics

**Validated Configuration (October 10, 2025):**
- Control loop frequency: 50Hz (stable)
- Policy switch time: <10ms
- Motion playback latency: <5ms
- Network latency (ethernet): 2-5ms
- Frame drops: 0-1 during initialization only

**Motion Statistics (dance2_subject1_12500):**
- Total frames: 857
- Duration: 28.57 seconds @ 30fps
- Loop quality: Seamless
- ONNX inference time: <10ms per frame

---

## References

**Configuration Files:**
- Main config: `external/RoboJuDo/robojudo/config/g1/g1_gui_deploy_cfg.py`
- Controller: `external/RoboJuDo/robojudo/controller/virtual_ctrl.py`
- Policy: `external/RoboJuDo/robojudo/policy/beyondmimic_policy.py`

**ONNX Policies:**
- Location: `external/RoboJuDo/assets/models/g1/beyondmimic/`
- Naming: `<motion_name>_<checkpoint>.onnx`

**Command File:**
- Path: `/tmp/robojudo_gui_commands.json`
- Format: JSON with command + timestamp

**Complete Workflow:** See `DEPLOYMENT_WORKFLOW.md`
**Sim2Real Fix:** See `DEPLOYMENT_FIX_NOTES.md`
