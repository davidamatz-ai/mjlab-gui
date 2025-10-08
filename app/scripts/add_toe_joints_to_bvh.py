#!/usr/bin/env python3
"""Add toe joints to BVH files that don't have them."""

import sys
import re

def add_toe_joints(input_file, output_file):
    """Add LeftToe and RightToe joints to BVH file."""

    with open(input_file, 'r') as f:
        lines = f.readlines()

    new_lines = []
    i = 0
    while i < len(lines):
        line = lines[i]
        new_lines.append(line)

        # Check if this is a foot joint
        if 'JOINT LeftFoot' in line or 'JOINT RightFoot' in line:
            foot_name = 'LeftToe' if 'Left' in line else 'RightToe'

            # Find the End Site and replace it with a toe joint
            j = i + 1
            indent = ''
            while j < len(lines):
                if 'End Site' in lines[j]:
                    # Get indentation
                    indent = lines[j][:lines[j].index('End Site')]

                    # Skip the End Site block
                    k = j
                    while k < len(lines) and '}' not in lines[k]:
                        k += 1

                    # Add toe joint instead
                    new_lines.append(indent + 'JOINT ' + foot_name + '\n')
                    new_lines.append(indent + '{\n')
                    new_lines.append(indent + '  OFFSET 5.0 0.0 10.0\n')
                    new_lines.append(indent + '  CHANNELS 3 Zrotation Xrotation Yrotation\n')
                    new_lines.append(indent + '  End Site\n')
                    new_lines.append(indent + '  {\n')
                    new_lines.append(indent + '    OFFSET 1 0 0\n')
                    new_lines.append(indent + '  }\n')
                    new_lines.append(indent + '}\n')

                    # Skip to after the original End Site
                    i = k
                    break
                elif 'JOINT' in lines[j] or 'MOTION' in lines[j]:
                    break
                else:
                    new_lines.append(lines[j])
                j += 1

        i += 1

    # Now we need to update the motion data to add 3 channels for each toe
    # Find MOTION section
    motion_idx = -1
    for idx, line in enumerate(new_lines):
        if 'MOTION' in line:
            motion_idx = idx
            break

    if motion_idx > 0:
        # Add 6 zero values (3 for each toe) to each frame
        for idx in range(motion_idx + 3, len(new_lines)):
            # This is a data line
            new_lines[idx] = new_lines[idx].rstrip() + ' 0.0 0.0 0.0 0.0 0.0 0.0\n'

    with open(output_file, 'w') as f:
        f.writelines(new_lines)

    print("Added LeftToe and RightToe joints to " + output_file)

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python add_toe_joints_to_bvh.py <input.bvh> <output.bvh>")
        sys.exit(1)

    add_toe_joints(sys.argv[1], sys.argv[2])
