#!/usr/bin/env python3
"""
Simple CSV Motion Splitter

Splits long motion CSV files into smaller segments based on motion pauses.
"""

import numpy as np
from pathlib import Path
import argparse


def split_csv_by_pauses(csv_file: str, output_dir: str, chunk_size: int = 500, pause_threshold: float = 0.001):
    """
    Split a CSV file into fixed-size chunks.
    
    Args:
        csv_file: Path to input CSV file
        output_dir: Directory to save split files
        chunk_size: Frames per segment
        pause_threshold: Not used (kept for compatibility)
    """
    # Read the CSV file
    print(f"Reading {csv_file}...")
    data = np.loadtxt(csv_file, delimiter=',')
    total_frames = len(data)
    print(f"Total frames: {total_frames}")
    
    # Split into fixed chunks
    boundaries = list(range(0, total_frames, chunk_size))
    if boundaries[-1] != total_frames:
        boundaries.append(total_frames)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Get base filename
    base_name = Path(csv_file).stem
    
    # Split and save segments
    print(f"\nSplitting into {len(boundaries) - 1} segments of ~{chunk_size} frames each...")
    for i in range(len(boundaries) - 1):
        start = boundaries[i]
        end = boundaries[i + 1]
        
        segment_data = data[start:end]
        
        # Save segment
        segment_name = f"{base_name}_part{i+1:03d}.csv"
        segment_path = output_path / segment_name
        
        np.savetxt(segment_path, segment_data, delimiter=',', fmt='%.6f')
        
        print(f"  Part {i+1:3d}: frames {start:5d}-{end:5d} ({end-start:4d} frames) -> {segment_name}")
    
    print(f"\n✓ Split complete! {len(boundaries) - 1} files saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Split long CSV motion files into smaller segments')
    parser.add_argument('--input', type=str, 
                       default='/home/mitch/Repositories/mjlab/app/datasets/LAFAN1_Retargeting_Dataset_Split/g1/jumps1_subject1.csv',
                       help='Input CSV file')
    parser.add_argument('--output', type=str,
                       default='/home/mitch/Repositories/mjlab/app/datasets/LAFAN1_Retargeting_Dataset_Split/g1/jumps1_subject1_split',
                       help='Output directory')
    parser.add_argument('--chunk_size', type=int, default=500,
                       help='Minimum frames per segment')
    parser.add_argument('--threshold', type=float, default=0.001,
                       help='Pause detection threshold')
    
    args = parser.parse_args()
    
    split_csv_by_pauses(args.input, args.output, args.chunk_size, args.threshold)


if __name__ == "__main__":
    main()

