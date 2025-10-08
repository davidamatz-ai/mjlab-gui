#!/usr/bin/env python3
"""
===============================================================================
Checkpoint Comparison Tool
===============================================================================

PURPOSE:
--------
Compare multiple trained checkpoints side-by-side with metrics and visualizations.

FEATURES:
---------
- Parse TensorBoard event files for training metrics
- Extract final performance statistics
- Generate comparison tables and charts
- Recommend best checkpoint for deployment

USAGE:
------
From GUI: Checkpoint Comparison tab
From CLI: python compare_checkpoints.py <checkpoint1> <checkpoint2> [checkpoint3] ...

Last Updated: October 6, 2025
===============================================================================
"""

import sys
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import json

def parse_tensorboard_events(checkpoint_path: Path) -> Dict:
    """
    Parse TensorBoard event files to extract training metrics.

    Args:
        checkpoint_path: Path to checkpoint directory

    Returns:
        Dictionary with metrics: {
            'mean_reward': float,
            'episode_length': float,
            'total_iterations': int,
            'training_time': float,
            'final_reward': float,
            'max_reward': float,
            'reward_history': List[Tuple[int, float]],  # (step, value)
        }
    """
    try:
        from tensorboard.backend.event_processing import event_accumulator
    except ImportError:
        # Fallback: return dummy data if TensorBoard not available
        return {
            'mean_reward': 0.0,
            'episode_length': 0.0,
            'total_iterations': 0,
            'training_time': 0.0,
            'final_reward': 0.0,
            'max_reward': 0.0,
            'reward_history': [],
            'error': 'TensorBoard not installed'
        }

    # Find event file
    event_files = list(checkpoint_path.glob("events.out.tfevents.*"))

    if not event_files:
        return {
            'mean_reward': 0.0,
            'episode_length': 0.0,
            'total_iterations': 0,
            'training_time': 0.0,
            'final_reward': 0.0,
            'max_reward': 0.0,
            'reward_history': [],
            'error': 'No TensorBoard events found'
        }

    # Load events
    ea = event_accumulator.EventAccumulator(str(checkpoint_path))
    ea.Reload()

    # Extract metrics
    metrics = {
        'mean_reward': 0.0,
        'episode_length': 0.0,
        'total_iterations': 0,
        'training_time': 0.0,
        'final_reward': 0.0,
        'max_reward': 0.0,
        'reward_history': [],
    }

    # Get scalar tags
    tags = ea.Tags().get('scalars', [])

    # Extract mean reward
    if 'train/mean_reward' in tags:
        rewards = ea.Scalars('train/mean_reward')
        if rewards:
            metrics['reward_history'] = [(r.step, r.value) for r in rewards]
            metrics['final_reward'] = rewards[-1].value
            metrics['max_reward'] = max(r.value for r in rewards)
            metrics['mean_reward'] = sum(r.value for r in rewards) / len(rewards)
            metrics['total_iterations'] = rewards[-1].step
            metrics['training_time'] = rewards[-1].wall_time - rewards[0].wall_time

    # Extract episode length
    if 'train/episode_length' in tags:
        ep_lens = ea.Scalars('train/episode_length')
        if ep_lens:
            metrics['episode_length'] = ep_lens[-1].value

    return metrics


def get_checkpoint_info(checkpoint_path: Path) -> Dict:
    """
    Get comprehensive checkpoint information.

    Returns:
        Dictionary with checkpoint details
    """
    info = {
        'path': str(checkpoint_path),
        'name': checkpoint_path.name,
        'task_type': 'Unknown',
        'motion_name': 'N/A',
        'num_models': 0,
        'latest_model': None,
        'creation_time': None,
        'size_mb': 0.0,
    }

    # Detect task type
    if 'tracking' in str(checkpoint_path).lower():
        info['task_type'] = 'Motion Imitation'
        # Extract motion name from folder
        parts = checkpoint_path.name.split('_', 3)
        if len(parts) >= 4:
            info['motion_name'] = parts[3]
    elif 'velocity' in str(checkpoint_path).lower():
        info['task_type'] = 'Velocity Tracking'

    # Count model files
    model_files = list(checkpoint_path.glob("model_*.pt"))
    info['num_models'] = len(model_files)

    if model_files:
        # Get latest model
        latest = max(model_files, key=lambda p: int(p.stem.split('_')[1]))
        info['latest_model'] = latest.name
        info['creation_time'] = latest.stat().st_mtime

    # Calculate total size
    total_size = sum(f.stat().st_size for f in checkpoint_path.rglob('*') if f.is_file())
    info['size_mb'] = total_size / (1024 * 1024)

    return info


def compare_checkpoints(checkpoint_paths: List[Path]) -> Dict:
    """
    Compare multiple checkpoints and generate comparison data.

    Args:
        checkpoint_paths: List of paths to checkpoint directories

    Returns:
        Comparison data dictionary
    """
    comparisons = []

    for cp_path in checkpoint_paths:
        if not cp_path.exists():
            continue

        # Get checkpoint info
        info = get_checkpoint_info(cp_path)

        # Parse TensorBoard metrics
        metrics = parse_tensorboard_events(cp_path)

        # Combine
        comparison = {**info, **metrics}
        comparisons.append(comparison)

    # Determine winner (highest final reward)
    if comparisons:
        winner_idx = max(range(len(comparisons)),
                        key=lambda i: comparisons[i].get('final_reward', 0.0))
        comparisons[winner_idx]['is_winner'] = True

    return {
        'checkpoints': comparisons,
        'num_compared': len(comparisons),
        'best_checkpoint': comparisons[winner_idx] if comparisons else None
    }


def format_comparison_table(comparison_data: Dict) -> str:
    """
    Format comparison data as a Markdown table.

    Args:
        comparison_data: Output from compare_checkpoints()

    Returns:
        Markdown table string
    """
    checkpoints = comparison_data['checkpoints']

    if not checkpoints:
        return "No checkpoints to compare"

    # Build table
    table = "| Checkpoint | Task | Motion | Final Reward | Max Reward | Iterations | Size (MB) | Winner |\n"
    table += "|------------|------|--------|--------------|------------|------------|-----------|--------|\n"

    for cp in checkpoints:
        name = cp['name'][:30]  # Truncate long names
        task = cp['task_type']
        motion = cp['motion_name'][:20] if cp['motion_name'] != 'N/A' else 'N/A'
        final_reward = f"{cp.get('final_reward', 0.0):.2f}"
        max_reward = f"{cp.get('max_reward', 0.0):.2f}"
        iterations = f"{cp.get('total_iterations', 0):,}"
        size = f"{cp['size_mb']:.1f}"
        winner = "🏆" if cp.get('is_winner', False) else ""

        table += f"| {name} | {task} | {motion} | {final_reward} | {max_reward} | {iterations} | {size} | {winner} |\n"

    return table


def generate_comparison_chart_data(comparison_data: Dict) -> str:
    """
    Generate JSON data for plotting comparison charts.

    Args:
        comparison_data: Output from compare_checkpoints()

    Returns:
        JSON string for Plotly or Chart.js
    """
    checkpoints = comparison_data['checkpoints']

    chart_data = {
        'labels': [],
        'final_rewards': [],
        'max_rewards': [],
        'iterations': [],
        'reward_curves': []
    }

    for cp in checkpoints:
        chart_data['labels'].append(cp['name'][:20])
        chart_data['final_rewards'].append(cp.get('final_reward', 0.0))
        chart_data['max_rewards'].append(cp.get('max_reward', 0.0))
        chart_data['iterations'].append(cp.get('total_iterations', 0))
        chart_data['reward_curves'].append(cp.get('reward_history', []))

    return json.dumps(chart_data, indent=2)


def main():
    """CLI entry point."""
    if len(sys.argv) < 3:
        print("Usage: python compare_checkpoints.py <checkpoint1> <checkpoint2> [checkpoint3] ...")
        print("\nExample:")
        print("  python compare_checkpoints.py \\")
        print("    logs/rsl_rl/g1_tracking/2025-10-04_18-08-26_fight1 \\")
        print("    logs/rsl_rl/g1_tracking/2025-10-04_15-06-36_dance2")
        return 1

    # Parse checkpoint paths
    checkpoint_paths = [Path(p) for p in sys.argv[1:]]

    print("🔍 Comparing Checkpoints...")
    print("=" * 60)

    # Run comparison
    comparison = compare_checkpoints(checkpoint_paths)

    # Display results
    print(f"\n📊 Comparison Results ({comparison['num_compared']} checkpoints)\n")
    print(format_comparison_table(comparison))

    # Show winner
    if comparison['best_checkpoint']:
        winner = comparison['best_checkpoint']
        print(f"\n🏆 Best Checkpoint: {winner['name']}")
        print(f"   Final Reward: {winner.get('final_reward', 0.0):.2f}")
        print(f"   Path: {winner['path']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
