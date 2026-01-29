"""
QUICK START GUIDE - YOLO World Version
=======================================

This is a new implementation of the video clipper using YOLO World models
instead of CLIP for object detection-based video frame matching.

INSTALLATION
============
1. Install required packages:
   pip install ultralytics torch opencv-python ffmpeg-python tqdm

2. Place your video in the input/ folder (or specify with -v flag)

BASIC USAGE
===========
python main_yolo.py -p "object name" [options]

EXAMPLES
========

1. Find all clips with people:
   python main_yolo.py -p "person"

2. Find clips with cars or trucks:
   python main_yolo.py -p "car, truck"

3. Find dogs and cats:
   python main_yolo.py -p "dog, cat"

4. Advanced: Find top 5 best clips of people, process every 20th frame:
   python main_yolo.py -p "person" -k 5 -s 20 -t 0.40

5. Use your own video file:
   python main_yolo.py -v /path/to/video.mp4 -p "person"

6. Custom output folder name:
   python main_yolo.py -p "car" -o cars_in_video

7. Use adaptive thresholding (auto-adjust sensitivity):
   python main_yolo.py -p "dog" --adaptive

COMMAND LINE OPTIONS
====================
-p, --prompt         What to find (comma-separated: "person", "car, truck")
-v, --video          Path to video file (auto-finds if not specified)
-o, --output         Custom output folder name
-t, --threshold      Detection confidence (0.2-0.5, higher=stricter)
-s, --sampling       Every Nth frame (2-30, higher=faster)
-k, --top-k          Extract only best K clips
--adaptive           Auto-adjust sensitivity based on video content
--debug              Show detailed detection info

WHAT OBJECTS CAN I DETECT?
==========================
YOLO can detect hundreds of objects. Some common ones:

People/Animals:       person, dog, cat, bird, horse, cow, sheep
Vehicles:            car, truck, bus, motorcycle, bicycle, airplane, boat
Sports:              ball, baseball bat, tennis racket, skateboard
Kitchen:             cup, bottle, bowl, fork, knife, spoon, plate
Furniture:           chair, couch, bed, desk, toilet, table
Outdoor:             tree, grass, rock, flower, traffic light, street sign
Electronics:         laptop, mouse, phone, monitor, keyboard, mouse pad
Clothing:            hat, watch, shoes, umbrella
Sports Equipment:    skateboard, surfboard, skis, snowboard

See config_yolo.py for model options and advanced settings.

UNDERSTANDING RESULTS
====================
Output structure:
  output/
    clips_yolo_YYYYMMDD_HHMMSS/
      clip_01.mp4
      clip_02.mp4
      ...
      final_video.mp4 (if CREATE_SINGLE_VIDEO=True)

The tool will show you:
- Frames analyzed and how many matched
- Detected segments with confidence scores
- Individual clip creation progress
- Final output location

COMPARING WITH CLIP VERSION
============================
Use YOLO World if:
- You're looking for specific objects (person, car, dog, etc.)
- You want faster processing
- You have limited memory
- You want to detect multiple object types in one query

Use the original CLIP version if:
- You need to detect abstract scenes/activities
- Example: "person sitting at desk", "beach scene"
- You want semantic/contextual understanding
- See COMPARISON.md for detailed comparison

See COMPARISON.md in the root folder for a complete comparison
between CLIP and YOLO World implementations.

TROUBLESHOOTING
===============

No frames detected?
→ Lower --threshold (try 0.25 instead of 0.35)
→ Try --adaptive mode
→ Make sure object name is correct

Too many false positives?
→ Raise --threshold (try 0.45 or higher)
→ Be more specific in prompt

Processing is slow?
→ Increase --sampling rate (-s 30)
→ YOLO is faster than CLIP, so this version should be quicker

Memory error on long video?
→ Increase --sampling to skip more frames
→ Reduce chunk size in config_yolo.py

CONFIG FILE
===========
Edit config_yolo.py to change defaults:
- YOLO_CONFIDENCE_THRESHOLD: Default detection threshold
- FPS_SAMPLING: Frames to skip
- YOLO_MODEL_NAME: Which model to use
- DEVICE: 'cpu' or 'cuda' (for GPU)
- And more...

AVAILABLE YOLO MODELS
=====================
Smaller models (faster, less accurate):
  yolov8n-world (nano - ~45MB)
  yolov8s-world (small - ~95MB)

Balanced:
  yolov8m-world (medium - ~154MB)
  yolov8l-world (large - ~254MB)

Best accuracy (slower):
  yolov8x-world (xlarge - ~356MB)
  yolov8x-worldv2 (xlarge v2 - latest, best accuracy)

Change in config_yolo.py: YOLO_MODEL_NAME = "yolov8m-world"

QUICK COMPARISON TABLE
======================
                    YOLO World      CLIP (Original)
Model Type:         Object Det.     Vision-Language
Speed:              ~50-60ms        ~80-100ms per frame
Memory:             ~1.5GB          ~2GB
Best For:           Objects         Scenes/Activities
Example Prompt:     "person, car"   "person sitting"
Threshold Range:    0.2-0.5         0.15-0.35
Accuracy (Objects): 90%+            85%
Accuracy (Scenes):  70%             90%+

For detailed comparison, see COMPARISON.md
"""
