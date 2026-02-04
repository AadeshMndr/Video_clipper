"""
Configuration for XCLIP-based Video Clipper
"""

# XCLIP Model Configuration
# XCLIP_MODEL_NAME = "microsoft/xclip-base-patch32"  # Can also use 'microsoft/xclip-base-patch16' for better quality
XCLIP_MODEL_NAME = "microsoft/xclip-base-patch16"  # Can also use 'microsoft/xclip-base-patch16' for better quality
DEVICE = "cpu"  # Change to "cpu" if no GPU available

# Video Processing Configuration
FRAMES_PER_SECOND = 2  # Extract 2 frames per second as requested
VIDEO_CLIP_DURATION = 8  # Duration of each video clip for XCLIP (in seconds)
NUM_FRAMES_PER_CLIP = 8  # Number of frames XCLIP uses per video clip
SLIDING_WINDOW_STEP = 2  # Step size for sliding window (in seconds)

# Matching Configuration
SIMILARITY_THRESHOLD = 0.25  # Minimum similarity score to consider a match (0-1 scale)
MIN_CLIP_LENGTH = 0.5  # Minimum length of extracted clips in seconds
MAX_CLIP_LENGTH = 30  # Maximum length of extracted clips in seconds
MERGE_THRESHOLD = 2  # Merge clips if they are within this many seconds of each other

# Output Configuration
OUTPUT_BASE_DIR = "output"
VIDEO_CODEC = "libx264"
AUDIO_CODEC = "aac"
VIDEO_QUALITY = 23  # Lower is better quality (18-28 is good range)

# Performance Configuration
BATCH_SIZE = 4  # Number of video clips to process in parallel
MAX_WORKERS = 4  # Number of threads for parallel processing

# Debug Configuration
SAVE_FRAMES = False  # Save extracted frames for debugging
VERBOSE = True  # Print detailed processing information
