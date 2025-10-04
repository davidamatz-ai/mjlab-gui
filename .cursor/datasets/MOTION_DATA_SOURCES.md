# Motion Data Sources for mjlab

## 🎯 Available Datasets

### 1. **LAFAN1 Retargeting Dataset** ⭐ (Best for mjlab)
**Location**: `.cursor/datasets/LAFAN1_Retargeting_Dataset/`

**What it is**: Professional motion capture data retargeted specifically for Unitree robots (G1, H1, H1_2)

**Motions available**:
- Walking (walk1, walk2, walk3, walk4)
- Running (run1, run2, sprint1) 
- Dancing (dance1, dance2)
- Jumping (jumps1)
- Fighting (fight1, fightAndSports1)
- Falling/Recovery (fallAndGetUp1, fallAndGetUp2, fallAndGetUp3)

**Format**: CSV files with 36 columns (root + 29 joints)
**Frame rate**: 30 FPS
**Quality**: Professional, robot-optimized

**Usage**: Direct upload to mjlab GUI (needs minor format conversion)

---

### 2. **Sample Motion Files** (For Testing)
**Location**: `.cursor/datasets/`

- **`sample_motion_data.csv`** - Basic test motion
- **`walking_motion.csv`** - Simple walking gait

**Usage**: Immediate testing of GUI workflow

---

### 3. **External Sources** (Require Download)

#### **DeepMimic Motion Clips**
- **Source**: https://github.com/xbpeng/DeepMimic
- **Format**: JSON files
- **Content**: Human motion capture
- **Usage**: Convert JSON → CSV

#### **CMU Motion Capture Database**
- **Source**: http://mocap.cs.cmu.edu/
- **Format**: BVH/AMC files
- **Content**: 2600+ motion sequences
- **Usage**: Convert BVH → CSV

#### **Human3.6M Dataset**
- **Source**: http://vision.imar.ro/human3.6m/
- **Format**: 3D poses
- **Content**: 3.6M human poses
- **Usage**: Convert 3D poses → joint angles

---

## 🚀 Quick Start Guide

### **Option 1: Use LAFAN1 Dataset (Recommended)**
```bash
# Navigate to dataset
cd .cursor/datasets/LAFAN1_Retargeting_Dataset/g1/

# Choose a motion (e.g., walking)
cp walk1_subject1.csv ../../../
cd ../../../

# Upload to GUI
# Go to http://localhost:7860 → Motion Imitation → Upload walk1_subject1.csv
```

### **Option 2: Use Dataset Browser (Recommended)**
```bash
# No file copying needed - use the integrated dataset browser
# Go to http://localhost:7860 → Motion Imitation → Select from dropdown
```

### **Option 3: Download External Data**
```bash
# DeepMimic
git clone https://github.com/xbpeng/DeepMimic.git
cd DeepMimic/data/motions/
# Convert JSON files to CSV format

# CMU mocap
wget http://mocap.cs.cmu.edu/subjects/01/01_01.bvh
# Convert BVH to CSV format
```

---

## 📋 Format Requirements

### **mjlab Expected Format**:
- **29 columns** (joint angles only, no root)
- **Units**: Radians
- **Frame rate**: Any (will be interpolated)
- **Header**: Optional (joint names)

### **LAFAN1 Format**:
- **36 columns** (root + 29 joints)
- **Units**: Radians + meters
- **Frame rate**: 30 FPS
- **Header**: None

### **Conversion Needed**:
```python
# Remove root joint (first 7 columns)
# Keep only joint angles (columns 8-36)
# Reorder to match mjlab joint order
```

---

## 🎭 Motion Categories

### **Locomotion** (Good for beginners):
- Walking gaits
- Running patterns
- Basic movement

### **Dynamic Motions** (Advanced):
- Jumping
- Dancing
- Sports movements

### **Complex Behaviors** (Expert):
- Fighting sequences
- Fall and recovery
- Multi-step actions

---

## 💡 Recommendations

### **For Testing GUI**:
1. Start with **dataset browser** (integrated in GUI)
2. Try **walking motions** (walk1_subject1)
3. Progress to **dance motions** (dance1_subject1)

### **For Research**:
1. Use **LAFAN1 dataset** (professional quality)
2. Supplement with **CMU mocap** (largest collection)
3. Add **custom motions** as needed

### **For Production**:
1. **LAFAN1** for robot-specific motions
2. **Custom capture** for specific behaviors
3. **Domain adaptation** for real robot deployment

---

## 🔧 Tools and Scripts

### **Available Scripts**:
- **`visualize_checkpoint.py`** - View trained policies
- **`rerun_visualize.py`** - View LAFAN1 motions
- **GUI motion processor** - Convert CSV to NPZ

### **Conversion Tools**:
- **BVH → CSV**: bvh-python, MotionBuilder
- **JSON → CSV**: Custom Python scripts
- **3D Poses → Angles**: Inverse kinematics

---

## 📊 Dataset Comparison

| Dataset | Quality | Robot-Specific | Size | Format | Ease of Use |
|---------|---------|----------------|------|--------|-------------|
| LAFAN1 | ⭐⭐⭐⭐⭐ | ✅ Yes | Medium | CSV | ⭐⭐⭐⭐ |
| Sample Files | ⭐⭐ | ✅ Yes | Small | CSV | ⭐⭐⭐⭐⭐ |
| DeepMimic | ⭐⭐⭐⭐ | ❌ No | Medium | JSON | ⭐⭐⭐ |
| CMU Mocap | ⭐⭐⭐⭐⭐ | ❌ No | Large | BVH | ⭐⭐ |
| Human3.6M | ⭐⭐⭐⭐ | ❌ No | Large | 3D Poses | ⭐⭐ |

**Winner**: LAFAN1 dataset for mjlab usage!
