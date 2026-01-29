"""Configuration file for YOLO World-based video clipper."""

import os

# Folder paths
INPUT_FOLDER = "input"
OUTPUT_FOLDER = "output"
TEMP_FRAMES_FOLDER = "temp_frames"

# Video processing settings
FPS_SAMPLING = 15  # Process every N frames (e.g., 2 = every 2nd frame, 5 = every 5th frame)

# YOLO detection confidence threshold (0.2-0.5 typical range, higher = stricter)
# Start with 0.35 for balanced detection
YOLO_CONFIDENCE_THRESHOLD = 0.35

# Chunk processing (to prevent memory crashes on long videos)
CHUNK_SIZE = 500  # Process this many frames at a time (adjust based on available RAM)

# Clip settings
MIN_CLIP_LENGTH_FRAMES = 0  # Minimum clip length in frames (0 = no minimum)
MAX_CLIPS = None  # Maximum number of clips to extract (None = no limit, or set to e.g., 5)
SEGMENT_MERGE_GAP = 15  # Frames gap allowed when merging segments (lower = keep more separate)

# YOLO model selection
# YOLO_MODEL_NAME = "yolov8x-worldv2"  # Use World model for best flexibility
YOLO_MODEL_NAME = "yoloe-26x-seg.pt"  # Or use YOLOE for segmentation
# YOLO_MODEL_NAME = "yoloe-11s-seg.pt"  # Or use YOLOE for segmentation
# YOLO_MODEL_NAME = "yolov8m"           # Or use regular YOLOv8 for predefined classes
DEVICE = "cpu"  # 'cuda' for GPU acceleration, 'cpu' for CPU

# Adaptive mode settings
USE_ADAPTIVE_THRESHOLD = False  # Automatically adjust threshold based on score distribution
ADAPTIVE_PERCENTILE = 85  # Use top N percentile of scores when adaptive (higher = more strict)

# Boundary refinement settings
REFINE_BOUNDARIES = True  # Use binary search to find precise clip boundaries in nearby frames
REFINEMENT_SEARCH_WINDOW = 30  # Search this many frames before/after matches for refinement
REFINE_SEARCH_THRESHOLD = None  # Confidence threshold for boundary refinement (None = use mean score of all analyzed frames)

# Output settings
CREATE_SINGLE_VIDEO = True  # Concatenate all clips into one video file
KEEP_INDIVIDUAL_CLIPS = False  # Keep individual clip files after concatenation
