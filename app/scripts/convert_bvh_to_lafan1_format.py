#!/usr/bin/env python3
"""
Convert a generic BVH file to LAFAN1-compatible joint naming.
"""

import sys
import re

# Joint name mapping: generic -> LAFAN1
JOINT_MAPPING = {
    "hip": "Hips",
    "abdomen": "Spine",
    "chest": "Spine2",  # GMR IK config expects Spine2 for torso
    "neck": "Neck",
    "head": "Head",

    # Right arm
    "rCollar": "RightShoulder",
    "rShldr": "RightArm",
    "rForeArm": "RightForeArm",
    "rHand": "RightHand",

    # Left arm
    "lCollar": "LeftShoulder",
    "lShldr": "LeftArm",
    "lForeArm": "LeftForeArm",
    "lHand": "LeftHand",

    # Right leg
    "rThigh": "RightUpLeg",
    "rShin": "RightLeg",
    "rFoot": "RightFoot",

    # Left leg
    "lThigh": "LeftUpLeg",
    "lShin": "LeftLeg",
    "lFoot": "LeftFoot",
}

def convert_bvh_joints(input_file, output_file):
    """Convert BVH joint names to LAFAN1 format."""

    with open(input_file, 'r') as f:
        content = f.read()

    # Replace joint names
    for old_name, new_name in JOINT_MAPPING.items():
        # Replace in JOINT declarations
        pattern = r'\bJOINT\s+' + re.escape(old_name) + r'\b'
        replacement = 'JOINT ' + new_name
        content = re.sub(pattern, replacement, content)

        # Replace in ROOT declarations
        pattern = r'\bROOT\s+' + re.escape(old_name) + r'\b'
        replacement = 'ROOT ' + new_name
        content = re.sub(pattern, replacement, content)

    with open(output_file, 'w') as f:
        f.write(content)

    print("Converted " + input_file + " -> " + output_file)
    print("Renamed " + str(len(JOINT_MAPPING)) + " joints to LAFAN1 format")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python convert_bvh_to_lafan1_format.py <input.bvh> <output.bvh>")
        sys.exit(1)

    convert_bvh_joints(sys.argv[1], sys.argv[2])
