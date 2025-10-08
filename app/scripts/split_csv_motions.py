#!/usr/bin/env python3
"""
Simple CSV Motion Splitter

Splits long motion CSV files into smaller chunks of a specified size.
No analysis, just simple splitting.
"""

import pandas as pd
import os
from pathlib import Path
import argparse

def split_csv_file(input_path, output_dir, chunk_size=1000):
    """
    Split a CSV file into smaller chunks.
    
    Args:
        input_path: Path to input CSV file
        output_dir: Directory to save split files
        chunk_size: Number of rows per chunk
    """
    # Load the CSV file
    df = pd.read_csv(input_path, header=None)
    total_rows = len(df)
    
    # Get base filename without extension
    base_name = Path(input_path).stem
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Calculate number of chunks needed
    num_chunks = (total_rows + chunk_size - 1) // chunk_size
    
    print(f"Splitting {input_path} ({total_rows} rows) into {num_chunks} chunks of {chunk_size} rows each")
    
    # Split into chunks
    for i in range(num_chunks):
        start_idx = i * chunk_size
        end_idx = min((i + 1) * chunk_size, total_rows)
        
        chunk = df.iloc[start_idx:end_idx]
        
        # Create output filename
        output_filename = f"{base_name}_chunk_{i+1:03d}.csv"
        output_file = output_path / output_filename
        
        # Save chunk
        chunk.to_csv(output_file, header=False, index=False)
        
        print(f"  Created: {output_filename} ({len(chunk)} rows)")
    
    return num_chunks

def main():
    parser = argparse.ArgumentParser(description='Split CSV motion files into smaller chunks')
    parser.add_argument('--input_dir', type=str, 
                       default='/home/mitch/Repositories/mjlab/app/datasets/LAFAN1_Retargeting_Dataset_Split/g1',
                       help='Input directory containing CSV files')
    parser.add_argument('--output_dir', type=str,
                       default='/home/mitch/Repositories/mjlab/app/datasets/split_motions',
                       help='Output directory for split files')
    parser.add_argument('--chunk_size', type=int, default=1000,
                       help='Number of rows per chunk')
    parser.add_argument('--file_pattern', type=str, default='*.csv',
                       help='File pattern to match')
    
    args = parser.parse_args()
    
    # Find CSV files
    input_path = Path(args.input_dir)
    csv_files = list(input_path.glob(args.file_pattern))
    
    if not csv_files:
        print(f"No CSV files found in {input_path}")
        return
    
    print(f"Found {len(csv_files)} CSV files to split")
    print(f"Chunk size: {args.chunk_size} rows")
    print(f"Output directory: {args.output_dir}")
    print()
    
    total_chunks = 0
    
    # Process each file
    for csv_file in csv_files:
        print(f"Processing: {csv_file.name}")
        try:
            chunks = split_csv_file(str(csv_file), args.output_dir, args.chunk_size)
            total_chunks += chunks
            print()
        except Exception as e:
            print(f"Error processing {csv_file.name}: {e}")
            print()
    
    print(f"Split complete!")
    print(f"Total chunks created: {total_chunks}")
    print(f"Output directory: {args.output_dir}")

if __name__ == "__main__":
    main()
