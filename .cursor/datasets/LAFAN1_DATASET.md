# LAFAN1 Retargeting Dataset

## Overview

The **LAFAN1 Retargeting Dataset** is a professional motion capture dataset specifically retargeted for Unitree humanoid robots. It contains high-quality motion data converted from the original LAFAN1 dataset to work with G1, H1, and H1_2 robots.

## Dataset Structure

```
LAFAN1_Retargeting_Dataset/
├── g1/                    # Unitree G1 robot motions
├── h1/                    # Unitree H1 robot motions  
├── h1_2/                  # Unitree H1_2 robot motions
├── robot_description/     # URDF files and meshes
├── meta_data/            # Dataset metadata
├── rerun_visualize.py    # Visualization script
└── README.md             # Original documentation
```

## Motion Categories

### Available Motions (per robot):
- **Walking**: walk1, walk2, walk3, walk4 (multiple subjects)
- **Running**: run1, run2, sprint1 (multiple subjects)
- **Dancing**: dance1, dance2 (multiple subjects)
- **Jumping**: jumps1 (multiple subjects)
- **Fighting**: fight1, fightAndSports1 (multiple subjects)
- **Falling/Recovery**: fallAndGetUp1, fallAndGetUp2, fallAndGetUp3 (multiple subjects)

### Motion Statistics:
- **Total motions**: ~40 per robot type
- **Frame rate**: 30 FPS
- **Duration**: Variable (typically 5-30 seconds)
- **Subjects**: Multiple performers per motion type

## G1 Robot Joint Configuration

The G1 robot has **36 DOF** (including root joint):

### Root Joint (7 DOF):
- Position: X, Y, Z
- Orientation: QX, QY, QZ, QW (quaternion)

### Legs (12 DOF each leg):
- left_hip_pitch_joint
- left_hip_roll_joint  
- left_hip_yaw_joint
- left_knee_joint
- left_ankle_pitch_joint
- left_ankle_roll_joint
- right_hip_pitch_joint
- right_hip_roll_joint
- right_hip_yaw_joint
- right_knee_joint
- right_ankle_pitch_joint
- right_ankle_roll_joint

### Waist (3 DOF):
- waist_yaw_joint
- waist_roll_joint
- waist_pitch_joint

### Arms (12 DOF each arm):
- left_shoulder_pitch_joint
- left_shoulder_roll_joint
- left_shoulder_yaw_joint
- left_elbow_joint
- left_wrist_roll_joint
- left_wrist_pitch_joint
- left_wrist_yaw_joint
- right_shoulder_pitch_joint
- right_shoulder_roll_joint
- right_shoulder_yaw_joint
- right_elbow_joint
- right_wrist_roll_joint
- right_wrist_pitch_joint
- right_wrist_yaw_joint

## CSV Format

Each CSV file contains:
- **Header**: No header row (just data)
- **Columns**: 36 values per row (root + 29 joints)
- **Units**: Radians for joint angles, meters for position
- **Frame rate**: 30 FPS
- **Data type**: Float values

### Example row format:
```
root_x,root_y,root_z,root_qx,root_qy,root_qz,root_qw,
left_hip_pitch,left_hip_roll,left_hip_yaw,left_knee,left_ankle_pitch,left_ankle_roll,
right_hip_pitch,right_hip_roll,right_hip_yaw,right_knee,right_ankle_pitch,right_ankle_roll,
waist_yaw,waist_roll,waist_pitch,
left_shoulder_pitch,left_shoulder_roll,left_shoulder_yaw,left_elbow,left_wrist_roll,left_wrist_pitch,left_wrist_yaw,
right_shoulder_pitch,right_shoulder_roll,right_shoulder_yaw,right_elbow,right_wrist_roll,right_wrist_pitch,right_wrist_yaw
```

## Usage with mjlab

### Direct Usage:
1. **Copy CSV file** to project root
2. **Use in GUI**: Upload to Motion Imitation tab
3. **Process**: Convert to NPZ format
4. **Train**: Use for motion imitation training

### Recommended Motions for Testing:
- **walk1_subject1.csv** - Basic walking (good for beginners)
- **dance1_subject1.csv** - Complex motion (advanced testing)
- **jumps1_subject1.csv** - Dynamic motion (challenging)

### Conversion for mjlab:
The CSV files need to be converted to match mjlab's expected format:
- **Remove root joint** (first 7 columns)
- **Reorder joints** to match mjlab's joint order
- **Adjust frame rate** if needed (30 FPS → 50 FPS)

## Quality Notes

### Strengths:
- ✅ **Professional quality** - Retargeted from high-quality mocap
- ✅ **Robot-specific** - Optimized for Unitree robots
- ✅ **Diverse motions** - Walking, running, dancing, fighting
- ✅ **Multiple subjects** - Varied performance styles
- ✅ **Complete sequences** - Full motion cycles

### Limitations:
- ⚠️ **Kinematic only** - No dynamic constraints
- ⚠️ **No actuator limits** - May exceed robot capabilities
- ⚠️ **Foot slippage possible** - Not perfectly constrained
- ⚠️ **Format mismatch** - Needs conversion for mjlab

## Visualization

Use the included visualization script:
```bash
cd LAFAN1_Retargeting_Dataset
python rerun_visualize.py --file_name walk1_subject1 --robot_type g1
```

## License

- **LAFAN1 data**: Creative Commons Attribution-NonCommercial-NoDerivatives 4.0
- **Retargeting code**: MIT License
- **Usage**: Research and educational purposes

## Integration with mjlab GUI

This dataset is **perfect for testing** the motion imitation workflow:

1. **Upload any G1 CSV file** to the GUI
2. **Process the motion** (Step 1)
3. **Train imitation policy** (Step 2)  
4. **Visualize results** (Step 3)

**Recommended first test**: `g1/walk1_subject1.csv`
