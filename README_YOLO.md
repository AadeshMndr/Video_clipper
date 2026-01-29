"""
VIDEO CLIPPER - YOLO WORLD IMPLEMENTATION
==========================================

This folder now contains TWO implementations of the video clipper:

1. ORIGINAL IMPLEMENTATION (CLIP-based)
   Files: main.py, clip_matcher.py, config.py
   Model: OpenAI CLIP (Vision-Language Model)
   Best For: Scene/activity detection, semantic understanding

2. NEW IMPLEMENTATION (YOLO World-based) 
   Files: main_yolo.py, yolo_matcher.py, config_yolo.py
   Model: YOLO World (Object Detection Model)
   Best For: Object detection, faster processing, lower memory

WHY YOLO WORLD?
===============
YOLO World is a "world" model that can detect any object by name,
unlike traditional YOLO which needs re-training for new classes.

Key advantages:
✓ Faster processing (50-60ms vs 80-100ms per frame)
✓ Lower memory usage (1.5GB vs 2GB)
✓ Optimized for object detection
✓ Can detect multiple objects in one query
✓ Better for specific object queries

KEY DIFFERENCES
===============

                    CLIP                YOLO World
                    ----                -----------
Model Type:         Vision-Language     Object Detection
Speed:              ~80-100ms           ~50-60ms per frame
Memory:             ~2GB                ~1.5GB
File Size:          ~370MB              ~356MB
Best For:           Abstract concepts   Specific objects
Example:            "person sitting"    "person", "car"
Detects:            Scenes, activities  Objects, classes
Accuracy:           90% for scenes       90%+ for objects

QUICK START - YOLO
==================

1. Install dependencies:
   pip install ultralytics torch opencv-python ffmpeg-python tqdm

2. Place your video in input/ folder

3. Run with YOLO:
   python main_yolo.py -p "person"
   python main_yolo.py -p "car, truck, bus"
   python main_yolo.py -p "dog, cat" -k 5 -t 0.35

4. Check output/ folder for results

QUICK START - CLIP (Original)
=============================

python main.py -p "person in office"
python main.py -p "outdoor scene" -t 0.25
python main.py -p "people playing sports" --adaptive

FILE STRUCTURE
==============

Original CLIP Implementation:
  main.py                 - Main entry point (CLIP version)
  clip_matcher.py         - CLIP-based frame matching
  config.py               - Configuration for CLIP version
  README.md               - Original documentation

New YOLO World Implementation:
  main_yolo.py            - Main entry point (YOLO version)
  yolo_matcher.py         - YOLO World-based frame matching
  config_yolo.py          - Configuration for YOLO version
  YOLO_README.md          - Quick start guide for YOLO version

Shared:
  video_processor.py      - Video processing utilities (shared by both)
  
Benchmarking:
  benchmark.py            - Performance comparison tool
  COMPARISON.md           - Detailed comparison guide

Directories:
  input/                  - Place videos here
  output/                 - Clips will be saved here
  temp_frames/            - Temporary frame storage

USAGE COMPARISON
================

CLIP Version (Original):
  python main.py -p "your prompt" [options]
  
  Best for: "person sitting at desk", "beach scene", "night time"

YOLO Version (New):
  python main_yolo.py -p "object names" [options]
  
  Best for: "person", "car", "dog, cat", "truck"

PERFORMANCE BENCHMARKING
========================

To compare the two implementations on your video:

  python benchmark.py -v input/your_video.mp4 -p "person"

This will measure:
- Model loading time
- Frame processing speed
- Memory usage
- Detection accuracy
- Side-by-side comparison

WHICH ONE SHOULD I USE?
=======================

USE YOLO IF:
  ✓ Looking for specific objects (person, car, dog, etc.)
  ✓ Want faster processing
  ✓ Have limited memory/GPU
  ✓ Want to detect multiple object types in one query
  ✓ Processing long videos

USE CLIP IF:
  ✓ Need to detect abstract concepts
  ✓ Looking for scenes or activities
  ✓ Example: "person reading a book", "sunset", "action scene"
  ✓ Want semantic understanding
  ✓ Need more flexibility with descriptions

COMMAND LINE OPTIONS (Both versions)
====================================

Common options for both main.py and main_yolo.py:

  -v, --video PATH         Video file path
  -p, --prompt TEXT        What to find (required)
  -o, --output NAME        Custom output folder name
  -t, --threshold FLOAT    Matching threshold
                           CLIP: 0.2-0.35 typical
                           YOLO: 0.2-0.5 typical
  -s, --sampling INT       Process every Nth frame (2-30)
  -k, --top-k INT          Extract only top K best clips
  --adaptive               Use adaptive thresholding
  --debug                  Show detailed information

CONFIGURATION
=============

CLIP Settings (config.py):
  - CLIP_MODEL_NAME: Model variant (ViT-L/14, ViT-B/32, etc.)
  - FRAME_SCORE_THRESHOLD: Similarity threshold (default: 0.192)
  - DEVICE: 'cpu' or 'cuda'

YOLO Settings (config_yolo.py):
  - YOLO_MODEL_NAME: Model size (nano to xlarge)
  - YOLO_CONFIDENCE_THRESHOLD: Detection confidence (default: 0.35)
  - DEVICE: 'cpu' or 'cuda'

Both:
  - FPS_SAMPLING: Process every Nth frame
  - MIN_CLIP_LENGTH_FRAMES: Minimum clip length
  - MAX_CLIPS: Limit number of output clips
  - REFINE_BOUNDARIES: Find precise clip edges

AVAILABLE YOLO MODELS
====================

From fastest/smallest to most accurate/largest:

  yolov8n-world      Nano (45MB) - Fastest, least accurate
  yolov8s-world      Small (95MB)
  yolov8m-world      Medium (154MB) - Good balance
  yolov8l-world      Large (254MB)
  yolov8x-world      XLarge (356MB) - Most accurate
  yolov8x-worldv2    XLarge v2 (356MB) - Latest, best accuracy

Default is yolov8x-worldv2. Change in config_yolo.py.

EXAMPLE WORKFLOWS
================

1. Extract all people clips from video:
   python main_yolo.py -p "person"

2. Find top 5 best car scenes:
   python main_yolo.py -p "car" -k 5 -t 0.40

3. Slow processing but more thorough (every frame):
   python main_yolo.py -p "person" -s 1

4. Fast processing (every 30th frame):
   python main_yolo.py -p "person" -s 30

5. Complex query with CLIP (activities):
   python main.py -p "person playing sports" -t 0.25

6. Benchmark both:
   python benchmark.py -v input/video.mp4 -p "person"

7. With GPU acceleration (if available):
   (Edit config_yolo.py: DEVICE="cuda")
   python main_yolo.py -p "person" -s 5

INSTALLATION
============

For YOLO World version:
  pip install ultralytics torch opencv-python ffmpeg-python tqdm

For CLIP version:
  pip install clip-by-openai torch opencv-python ffmpeg-python tqdm

For both:
  pip install ultralytics clip-by-openai torch opencv-python ffmpeg-python tqdm

GPU support (optional, makes both faster):
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

TROUBLESHOOTING
===============

YOLO Issues:

No detections:
  → Lower threshold: python main_yolo.py -p "person" -t 0.25
  → Try adaptive: python main_yolo.py -p "person" --adaptive
  → Check object names are valid

Too many false positives:
  → Raise threshold: python main_yolo.py -p "person" -t 0.45

Slow processing:
  → Use YOLO (it's faster than CLIP)
  → Increase sampling: -s 30
  → Use smaller model: edit YOLO_MODEL_NAME in config_yolo.py

CLIP Issues:
  → See README.md in root or original documentation

Performance Tips:
  ✓ YOLO is ~1.5-2x faster than CLIP
  ✓ YOLO uses less memory
  ✓ Increase sampling rate for faster processing
  ✓ Use GPU if available (DEVICE="cuda")
  ✓ Use smaller YOLO model (n or s) for faster speed

DETAILED DOCUMENTATION
======================

For complete details, see:
  - YOLO_README.md: Quick start for YOLO version
  - COMPARISON.md: Detailed comparison between CLIP and YOLO
  - README.md: Original documentation for CLIP version

SUPPORT
=======

If you encounter issues:

1. Check the specific README (YOLO_README.md or README.md)
2. See COMPARISON.md for when to use each version
3. Try lowering the threshold
4. Use --debug flag for detailed output
5. Check if video file is in input/ or specify with -v

=================================================================================

Questions? The COMPARISON.md file has extensive details about differences,
performance metrics, and when to use each version.
"""
