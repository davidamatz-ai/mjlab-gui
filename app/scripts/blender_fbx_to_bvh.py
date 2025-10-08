#!/usr/bin/env blender --background --python
"""
Blender script to convert FBX to BVH with proper scaling.

Usage:
    blender --background --python blender_fbx_to_bvh.py -- <input.fbx> <output.bvh>
"""

import bpy
import sys
import os
import math

# Get command line arguments after the "--"
argv = sys.argv
argv = argv[argv.index("--") + 1:]  # Get all args after --

if len(argv) < 2:
    print("Usage: blender --background --python blender_fbx_to_bvh.py -- <input.fbx> <output.bvh>")
    sys.exit(1)

input_fbx = argv[0]
output_bvh = argv[1]

print(f"\n{'='*60}")
print(f"FBX to BVH Conversion with Blender")
print(f"{'='*60}")
print(f"Input:  {input_fbx}")
print(f"Output: {output_bvh}")
print(f"{'='*60}\n")

# Clear the default scene
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()

# Import FBX
print("Importing FBX...")
try:
    bpy.ops.import_scene.fbx(filepath=input_fbx)
    print("✓ FBX imported successfully")
except Exception as e:
    print(f"✗ Error importing FBX: {e}")
    sys.exit(1)

# Get all armatures
armatures = [obj for obj in bpy.data.objects if obj.type == 'ARMATURE']

if not armatures:
    print("✗ No armature found in FBX file")
    sys.exit(1)

armature = armatures[0]
print(f"✓ Found armature: {armature.name}")

# Select the armature
bpy.context.view_layer.objects.active = armature
armature.select_set(True)

# Get armature data
print(f"\n[Armature Analysis]")
print(f"Bones: {len(armature.data.bones)}")

# Find key bones to calculate height
bones = armature.data.bones
hip_bone = None
head_bone = None
foot_bone = None

for bone in bones:
    name_lower = bone.name.lower()
    if 'hip' in name_lower or 'pelvis' in name_lower:
        hip_bone = bone
    elif 'head' in name_lower and 'end' not in name_lower:
        head_bone = bone
    elif 'foot' in name_lower and 'left' in name_lower:
        foot_bone = bone

# Calculate skeleton dimensions
if hip_bone and head_bone and foot_bone:
    # Get world space positions
    hip_pos = armature.matrix_world @ hip_bone.head_local
    head_pos = armature.matrix_world @ head_bone.head_local
    foot_pos = armature.matrix_world @ foot_bone.head_local

    height = head_pos.z - foot_pos.z

    print(f"Hip bone: {hip_bone.name} at {hip_pos}")
    print(f"Head bone: {head_bone.name} at {head_pos}")
    print(f"Foot bone: {foot_bone.name} at {foot_pos}")
    print(f"Skeleton height: {height:.3f} m")

    # Scale to realistic human height (1.75m)
    target_height = 1.75
    if abs(height) > 0.01:  # Avoid division by zero
        scale_factor = target_height / abs(height)
        print(f"\nScaling skeleton by {scale_factor:.3f}x to reach {target_height}m")

        # Apply scale
        armature.scale = (scale_factor, scale_factor, scale_factor)
        bpy.ops.object.transform_apply(scale=True)
        print("✓ Scale applied")
else:
    print("⚠ Could not find hip/head/foot bones for height calculation")
    print("Exporting without scaling...")

# Export to BVH
print(f"\nExporting to BVH...")
try:
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_bvh) if os.path.dirname(output_bvh) else '.', exist_ok=True)

    # Export BVH with standard format (root has position, others only rotation)
    bpy.ops.export_anim.bvh(
        filepath=output_bvh,
        check_existing=False,
        global_scale=1.0,
        frame_start=bpy.context.scene.frame_start,
        frame_end=bpy.context.scene.frame_end,
        rotate_mode='NATIVE',
        root_transform_only=True  # Only root has position channels
    )
    print(f"✓ BVH exported to: {output_bvh}")

    # Print file info
    if os.path.exists(output_bvh):
        size = os.path.getsize(output_bvh)
        print(f"  File size: {size / 1024:.1f} KB")

except Exception as e:
    print(f"✗ Error exporting BVH: {e}")
    sys.exit(1)

print(f"\n{'='*60}")
print(f"Conversion complete!")
print(f"{'='*60}\n")
