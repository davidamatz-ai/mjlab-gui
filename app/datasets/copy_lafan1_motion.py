#!/usr/bin/env python3
"""
Copy LAFAN1 motion files to project root for easy GUI access.
Usage: python copy_lafan1_motion.py [motion_name] [robot_type]
"""

import sys
import shutil
from pathlib import Path

def list_available_motions():
    """List all available motions in the LAFAN1 dataset."""
    dataset_path = Path(__file__).parent / "LAFAN1_Retargeting_Dataset"
    
    if not dataset_path.exists():
        print("❌ LAFAN1 dataset not found!")
        return
    
    print("📁 Available motions in LAFAN1 dataset:")
    print()
    
    for robot_type in ["g1", "h1", "h1_2"]:
        robot_path = dataset_path / robot_type
        if robot_path.exists():
            print(f"🤖 {robot_type.upper()} Robot:")
            motions = sorted([f.stem for f in robot_path.glob("*.csv")])
            for motion in motions:
                print(f"   - {motion}")
            print()

def copy_motion(motion_name, robot_type="g1"):
    """Copy a specific motion file to project root."""
    dataset_path = Path(__file__).parent / "LAFAN1_Retargeting_Dataset"
    source_file = dataset_path / robot_type / f"{motion_name}.csv"
    target_file = Path.cwd() / f"{motion_name}_{robot_type}.csv"
    
    if not source_file.exists():
        print(f"❌ Motion '{motion_name}' not found for robot '{robot_type}'")
        print(f"   Looking for: {source_file}")
        return False
    
    try:
        shutil.copy2(source_file, target_file)
        print(f"✅ Copied {motion_name} ({robot_type}) to project root")
        print(f"   Source: {source_file}")
        print(f"   Target: {target_file}")
        print()
        print("🎯 Next steps:")
        print("   1. Open GUI: http://localhost:7860")
        print("   2. Go to '🎭 Motion Imitation' tab")
        print("   3. Upload the copied CSV file")
        print("   4. Process and train!")
        return True
    except Exception as e:
        print(f"❌ Error copying file: {e}")
        return False

def main():
    """Main function."""
    if len(sys.argv) == 1:
        print("🎭 LAFAN1 Motion Copier")
        print("=" * 50)
        print()
        list_available_motions()
        print("Usage:")
        print("  python copy_lafan1_motion.py [motion_name] [robot_type]")
        print()
        print("Examples:")
        print("  python copy_lafan1_motion.py walk1_subject1 g1")
        print("  python copy_lafan1_motion.py dance1_subject1 g1")
        print("  python copy_lafan1_motion.py jumps1_subject1 g1")
        return
    
    motion_name = sys.argv[1]
    robot_type = sys.argv[2] if len(sys.argv) > 2 else "g1"
    
    print(f"🎭 Copying LAFAN1 motion: {motion_name} ({robot_type})")
    print("=" * 50)
    
    success = copy_motion(motion_name, robot_type)
    
    if not success:
        print()
        print("💡 Try listing available motions:")
        print("  python copy_lafan1_motion.py")

if __name__ == "__main__":
    main()
