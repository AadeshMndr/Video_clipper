#!/usr/bin/env python3
"""
Simple test script to verify both implementations work.
Run this to test if your setup is correct.
"""

import os
import sys
from pathlib import Path

print("\n" + "="*60)
print("VIDEO CLIPPER - SETUP VERIFICATION")
print("="*60 + "\n")

# Check Python version
print("✓ Python version:", sys.version.split()[0])

# Check required files
print("\nChecking for required files...")
required_files = {
    'main.py': 'CLIP version',
    'main_yolo.py': 'YOLO version (NEW)',
    'clip_matcher.py': 'CLIP matching',
    'yolo_matcher.py': 'YOLO matching (NEW)',
    'config.py': 'CLIP config',
    'config_yolo.py': 'YOLO config (NEW)',
    'video_processor.py': 'Video utilities',
    'benchmark.py': 'Benchmarking tool (NEW)'
}

missing = []
for filename, description in required_files.items():
    if Path(filename).exists():
        print(f"  ✓ {filename:<25} ({description})")
    else:
        print(f"  ✗ {filename:<25} ({description}) - MISSING!")
        missing.append(filename)

if missing:
    print(f"\nError: Missing {len(missing)} file(s)!")
    sys.exit(1)

# Check directories
print("\nChecking directories...")
dirs_needed = ['input', 'output', 'temp_frames']
for dirname in dirs_needed:
    if Path(dirname).exists():
        print(f"  ✓ {dirname}/")
    else:
        print(f"  ✗ {dirname}/ - MISSING! Creating...")
        Path(dirname).mkdir(exist_ok=True)

# Check documentation
print("\nDocumentation files:")
docs = {
    'README.md': 'Original documentation',
    'README_YOLO.md': 'Overview (NEW)',
    'YOLO_README.md': 'YOLO quick start (NEW)',
    'COMPARISON.md': 'Feature comparison (NEW)',
    'IMPLEMENTATION_SUMMARY.md': 'What\'s new (NEW)',
    'QUICK_REFERENCE.txt': 'Quick reference (NEW)'
}

for docfile, desc in docs.items():
    if Path(docfile).exists():
        print(f"  ✓ {docfile:<30} ({desc})")
    else:
        print(f"  ✗ {docfile:<30} (MISSING)")

# Try to import modules
print("\nChecking Python packages...")
packages = [
    ('torch', 'PyTorch'),
    ('cv2', 'OpenCV'),
    ('numpy', 'NumPy'),
    ('tqdm', 'tqdm'),
]

missing_packages = []
for module_name, display_name in packages:
    try:
        __import__(module_name)
        print(f"  ✓ {display_name:<15} installed")
    except ImportError:
        print(f"  ✗ {display_name:<15} NOT installed")
        missing_packages.append(display_name)

# Check for CLIP
try:
    import clip
    print(f"  ✓ {'CLIP':<15} installed")
except ImportError:
    print(f"  ✗ {'CLIP':<15} NOT installed")
    missing_packages.append('CLIP (clip-by-openai)')

# Check for YOLO
try:
    from ultralytics import YOLO
    print(f"  ✓ {'YOLO (NEW)':<15} installed")
except ImportError:
    print(f"  ✗ {'YOLO (NEW)':<15} NOT installed")
    missing_packages.append('YOLO (ultralytics)')

if missing_packages:
    print(f"\nMissing {len(missing_packages)} package(s). Install with:")
    print("  pip install ultralytics clip-by-openai torch opencv-python ffmpeg-python tqdm")

# Check for video in input folder
print("\nChecking for test video...")
video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm'}
video_found = False
for file in Path('input').glob('*'):
    if file.suffix.lower() in video_extensions:
        print(f"  ✓ Found video: {file.name}")
        video_found = True

if not video_found:
    print(f"  ✗ No video found in input/ folder")
    print("    Place a video file there to test the clipper")

# Summary
print("\n" + "="*60)
print("SUMMARY")
print("="*60)

if not missing and not missing_packages and video_found:
    print("\n✓ Everything is set up correctly!")
    print("\nYou can now run:")
    print("  python main_yolo.py -p \"person\"          # YOLO version (NEW)")
    print("  python main.py -p \"person\"               # CLIP version (original)")
    print("  python benchmark.py -v input/your_video.mp4 -p \"person\"")
else:
    print("\n⚠ Some setup issues found:")
    if missing:
        print(f"  • Missing {len(missing)} file(s) - recreate the project")
    if missing_packages:
        print(f"  • Missing {len(missing_packages)} package(s):")
        for pkg in missing_packages:
            print(f"    - {pkg}")
    if not video_found:
        print("  • No test video in input/ folder")

print("\n" + "="*60)
print("DOCUMENTATION")
print("="*60)
print("""
Start here:
  1. Read QUICK_REFERENCE.txt for commands
  2. Read COMPARISON.md for detailed comparison
  3. Run: python main_yolo.py -p "person"

Key files:
  • main_yolo.py       - NEW YOLO World implementation
  • main.py            - Original CLIP implementation
  • benchmark.py       - Performance comparison tool

Documentation:
  • YOLO_README.md     - YOLO quick start
  • README_YOLO.md     - Overview of both
  • COMPARISON.md      - Detailed comparison
  • QUICK_REFERENCE.txt - Quick commands
""")
print("="*60 + "\n")
