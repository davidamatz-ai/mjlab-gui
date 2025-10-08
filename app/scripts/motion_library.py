#!/usr/bin/env python3
"""
===============================================================================
Motion Library Manager
===============================================================================

PURPOSE:
--------
Organize, browse, and manage processed motion files with tagging and search.

FEATURES:
---------
- Scan and catalog all processed motions
- Tag motions with categories (dance, sports, locomotion, etc.)
- Search and filter by name, tags, date
- Delete old experiments
- Star favorites
- Generate thumbnails from videos

USAGE:
------
From GUI: Motion Library tab
From CLI: python motion_library.py [--scan] [--tag motion_name tag] [--search query]

Last Updated: October 6, 2025
===============================================================================
"""

import sys
import json
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime
import shutil

# Default motion categories
DEFAULT_TAGS = [
    "dance",
    "sports",
    "locomotion",
    "interaction",
    "martial_arts",
    "acrobatics",
    "custom",
    "test",
    "favorite"
]

LIBRARY_DB_PATH = Path("app/datasets/motion_library.json")


def get_motion_info(motion_folder: Path) -> Dict:
    """
    Extract information about a processed motion.

    Args:
        motion_folder: Path to processed motion folder

    Returns:
        Dictionary with motion metadata
    """
    info = {
        'name': motion_folder.name,
        'path': str(motion_folder),
        'has_npz': False,
        'has_video': False,
        'has_log': False,
        'size_mb': 0.0,
        'frames': 0,
        'duration': 0.0,
        'fps': 0,
        'creation_time': None,
        'tags': [],
        'starred': False,
        'notes': '',
    }

    # Check for files
    npz_file = motion_folder / "motion.npz"
    video_file = motion_folder / "motion.mp4"
    log_file = motion_folder / "processing.log"

    info['has_npz'] = npz_file.exists()
    info['has_video'] = video_file.exists()
    info['has_log'] = log_file.exists()

    # Calculate size
    total_size = sum(f.stat().st_size for f in motion_folder.rglob('*') if f.is_file())
    info['size_mb'] = total_size / (1024 * 1024)

    # Get creation time
    if npz_file.exists():
        info['creation_time'] = npz_file.stat().st_mtime

    # Extract motion data if NPZ exists
    if npz_file.exists():
        try:
            import numpy as np
            data = np.load(str(npz_file))
            if 'joint_pos' in data:
                info['frames'] = data['joint_pos'].shape[0]
            if 'fps' in data:
                info['fps'] = int(data['fps'][0])
                if info['frames'] > 0:
                    info['duration'] = info['frames'] / info['fps']
        except Exception as e:
            info['error'] = str(e)

    return info


def scan_motion_library(processed_dir: Path = Path("app/datasets/processed")) -> List[Dict]:
    """
    Scan the processed motions directory and catalog all motions.

    Args:
        processed_dir: Directory containing processed motions

    Returns:
        List of motion info dictionaries
    """
    motions = []

    if not processed_dir.exists():
        return motions

    # Scan all subdirectories
    for motion_folder in processed_dir.iterdir():
        if not motion_folder.is_dir():
            continue

        # Skip hidden folders
        if motion_folder.name.startswith('.'):
            continue

        info = get_motion_info(motion_folder)
        motions.append(info)

    # Sort by creation time (newest first), handle None values
    motions.sort(key=lambda m: m.get('creation_time') or 0, reverse=True)

    return motions


def load_library_db() -> Dict:
    """Load motion library database with tags and metadata."""
    if LIBRARY_DB_PATH.exists():
        try:
            with open(LIBRARY_DB_PATH, 'r') as f:
                return json.load(f)
        except:
            return {'motions': {}, 'version': '1.0'}
    return {'motions': {}, 'version': '1.0'}


def save_library_db(db: Dict):
    """Save motion library database."""
    LIBRARY_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LIBRARY_DB_PATH, 'w') as f:
        json.dump(db, f, indent=2)


def tag_motion(motion_name: str, tags: List[str]):
    """
    Add tags to a motion.

    Args:
        motion_name: Name of the motion folder
        tags: List of tags to add
    """
    db = load_library_db()

    if motion_name not in db['motions']:
        db['motions'][motion_name] = {}

    if 'tags' not in db['motions'][motion_name]:
        db['motions'][motion_name]['tags'] = []

    # Add new tags
    for tag in tags:
        if tag not in db['motions'][motion_name]['tags']:
            db['motions'][motion_name]['tags'].append(tag)

    save_library_db(db)


def star_motion(motion_name: str, starred: bool = True):
    """Star/unstar a motion as favorite."""
    db = load_library_db()

    if motion_name not in db['motions']:
        db['motions'][motion_name] = {}

    db['motions'][motion_name]['starred'] = starred

    save_library_db(db)


def add_notes(motion_name: str, notes: str):
    """Add notes to a motion."""
    db = load_library_db()

    if motion_name not in db['motions']:
        db['motions'][motion_name] = {}

    db['motions'][motion_name]['notes'] = notes

    save_library_db(db)


def search_motions(query: str, tag_filter: Optional[str] = None, starred_only: bool = False) -> List[Dict]:
    """
    Search and filter motions.

    Args:
        query: Search query (matches motion name)
        tag_filter: Filter by tag
        starred_only: Show only starred motions

    Returns:
        List of matching motions
    """
    # Get all motions
    all_motions = scan_motion_library()

    # Load tags and metadata
    db = load_library_db()

    # Merge database info
    for motion in all_motions:
        motion_name = motion['name']
        if motion_name in db['motions']:
            motion.update(db['motions'][motion_name])

    # Filter
    results = []
    for motion in all_motions:
        # Text search
        if query and query.lower() not in motion['name'].lower():
            continue

        # Tag filter
        if tag_filter and tag_filter not in motion.get('tags', []):
            continue

        # Starred filter
        if starred_only and not motion.get('starred', False):
            continue

        results.append(motion)

    return results


def delete_motion(motion_name: str) -> bool:
    """
    Delete a motion from the library.

    Args:
        motion_name: Name of the motion folder to delete

    Returns:
        True if deleted successfully
    """
    motion_path = Path("app/datasets/processed") / motion_name

    if not motion_path.exists():
        return False

    try:
        shutil.rmtree(motion_path)

        # Remove from database
        db = load_library_db()
        if motion_name in db['motions']:
            del db['motions'][motion_name]
        save_library_db(db)

        return True
    except Exception as e:
        print(f"Error deleting motion: {e}")
        return False


def get_library_stats() -> Dict:
    """Get statistics about the motion library."""
    motions = scan_motion_library()
    db = load_library_db()

    # Merge tags
    for motion in motions:
        motion_name = motion['name']
        if motion_name in db['motions']:
            motion['tags'] = db['motions'][motion_name].get('tags', [])

    stats = {
        'total_motions': len(motions),
        'total_size_mb': sum(m['size_mb'] for m in motions),
        'with_video': sum(1 for m in motions if m['has_video']),
        'starred': sum(1 for m in motions if m.get('starred', False)),
        'total_duration': sum(m.get('duration', 0) for m in motions),
        'tags_distribution': {},
        'recent_motions': sorted(motions, key=lambda m: m.get('creation_time') or 0, reverse=True)[:5]
    }

    # Count tags
    all_tags = []
    for motion in motions:
        all_tags.extend(motion.get('tags', []))

    for tag in set(all_tags):
        stats['tags_distribution'][tag] = all_tags.count(tag)

    return stats


def format_library_table(motions: List[Dict], max_rows: int = 20) -> str:
    """Format motion library as a table."""
    if not motions:
        return "No motions found"

    table = "| Name | Tags | Duration | Size | Video | Starred | Created |\n"
    table += "|------|------|----------|------|-------|---------|----------|\n"

    for motion in motions[:max_rows]:
        name = motion['name'][:30]
        tags = ", ".join(motion.get('tags', [])[:3])
        if not tags:
            tags = "-"
        duration = f"{motion.get('duration', 0):.1f}s" if motion.get('duration') else "-"
        size = f"{motion['size_mb']:.1f}MB"
        video = "✓" if motion['has_video'] else "✗"
        starred = "⭐" if motion.get('starred', False) else ""
        created = datetime.fromtimestamp(motion['creation_time']).strftime('%Y-%m-%d') if motion.get('creation_time') else "-"

        table += f"| {name} | {tags} | {duration} | {size} | {video} | {starred} | {created} |\n"

    if len(motions) > max_rows:
        table += f"\n*Showing {max_rows} of {len(motions)} motions*\n"

    return table


def main():
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Motion Library Manager")
    parser.add_argument('--scan', action='store_true', help="Scan and display library")
    parser.add_argument('--search', type=str, help="Search motions")
    parser.add_argument('--tag', nargs=2, metavar=('MOTION', 'TAG'), help="Tag a motion")
    parser.add_argument('--star', type=str, help="Star a motion")
    parser.add_argument('--delete', type=str, help="Delete a motion")
    parser.add_argument('--stats', action='store_true', help="Show library statistics")

    args = parser.parse_args()

    if args.scan:
        print("📚 Motion Library")
        print("=" * 60)
        motions = scan_motion_library()
        print(format_library_table(motions))

    elif args.search:
        print(f"🔍 Searching for: {args.search}")
        results = search_motions(args.search)
        print(format_library_table(results))

    elif args.tag:
        motion_name, tag = args.tag
        tag_motion(motion_name, [tag])
        print(f"✅ Tagged '{motion_name}' with '{tag}'")

    elif args.star:
        star_motion(args.star, True)
        print(f"⭐ Starred '{args.star}'")

    elif args.delete:
        if delete_motion(args.delete):
            print(f"🗑️  Deleted '{args.delete}'")
        else:
            print(f"❌ Failed to delete '{args.delete}'")

    elif args.stats:
        stats = get_library_stats()
        print("📊 Library Statistics")
        print("=" * 60)
        print(f"Total Motions: {stats['total_motions']}")
        print(f"Total Size: {stats['total_size_mb']:.1f} MB")
        print(f"With Video: {stats['with_video']}")
        print(f"Starred: {stats['starred']}")
        print(f"Total Duration: {stats['total_duration']:.1f}s")
        print(f"\nTag Distribution:")
        for tag, count in stats['tags_distribution'].items():
            print(f"  {tag}: {count}")

    else:
        parser.print_help()

    return 0


if __name__ == "__main__":
    sys.exit(main())
