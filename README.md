# Video Clipper - AI-Powered Text-Based Video Extraction

A Python application that automatically extracts video clips matching text descriptions using OpenAI's CLIP model.

## Overview

This application uses **CLIP (Contrastive Language-Image Pre-training)** to find clips in videos that match text prompts. You simply:

1. Place a video in the `input/` folder
2. Provide a text description of what you want to find
3. The app extracts matching clips to the `output/` folder

### Key Features

- **Text-to-Video Matching**: Uses CLIP to understand semantic meaning of text and images
- **Automatic Clip Detection**: Identifies continuous segments matching your prompt
- **Smart Merging**: Automatically merges nearby matching segments into coherent clips
- **GPU Support**: Automatically uses CUDA if available, falls back to CPU
- **Configurable Settings**: Adjust thresholds, sampling rates, and more

## Tools Used

### 1. **CLIP (Contrastive Language-Image Pre-training)**
   - **What it does**: A neural network that understands both text and images in the same "space"
   - **Why CLIP**: It's trained on 400M image-text pairs and understands semantic relationships
   - **How it works**: 
     - Encodes text prompts into embedding vectors
     - Encodes video frames into the same embedding space
     - Calculates similarity scores between prompt and frames
   - **Advantages**: 
     - Works without training on specific objects/actions
     - Understands abstract concepts ("person jumping", "sunset", "car crash")
     - Zero-shot learning - no fine-tuning needed

### 2. **OpenCV**
   - Frame extraction and video information retrieval
   - Converts video frames between color spaces (BGR to RGB)

### 3. **FFmpeg**
   - Creates video clips with proper encoding
   - Efficiently extracts time ranges from videos
   - Preserves video/audio quality

### 4. **PyTorch**
   - Runs the CLIP model
   - GPU acceleration support

## Installation

### Prerequisites
- Python 3.8+
- FFmpeg (for video encoding)
  ```bash
  # Ubuntu/Debian
  sudo apt-get install ffmpeg
  
  # macOS
  brew install ffmpeg
  ```

### Setup

1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Create the input folder and add your video:
   ```bash
   # Video goes in: input/your_video.mp4
   ```

## Usage

### Basic Usage

Place a video in the `input/` folder, then run:

```bash
python main.py -p "your text prompt here"
```

**Example:**
```bash
python main.py -p "person jumping"
python main.py -p "sunset over the ocean"
python main.py -p "car crash"
python main.py -p "people dancing at a party"
```

### Advanced Options

```bash
python main.py -p "your prompt" [OPTIONS]
```

**Options:**
- `-v, --video PATH`: Specify video path (if not in input/ folder)
- `-p, --prompt TEXT`: Text description (required)
- `-o, --output NAME`: Custom output folder name
- `-t, --threshold FLOAT`: Confidence threshold 0.0-1.0 (default: 0.25)
- `-s, --sampling INT`: Frame sampling rate (default: 2 = every 2nd frame)

**Examples:**
```bash
# Use custom video path
python main.py -v /path/to/video.mp4 -p "dogs playing"

# Stricter matching (higher threshold)
python main.py -p "person coding" -t 0.35

# Extract more frames for better accuracy (slower)
python main.py -p "bird flying" -s 1

# Custom output name
python main.py -p "explosion" -o "explosion_clips"
```

## Configuration

Edit `config.py` to adjust default behavior:

```python
FPS_SAMPLING = 2              # Extract every Nth frame (lower = more frames, slower)
FRAME_SCORE_THRESHOLD = 0.25  # Confidence threshold (0.0-1.0)
MIN_CLIP_LENGTH_FRAMES = 30   # Minimum clip length (~1 second at 30fps)
CLIP_MODEL_NAME = "ViT-B/32"  # Model variant (faster, balanced)
```

### Model Options

- **ViT-B/32** (default): Fast, good accuracy, ~350MB
- **ViT-B/16**: Slower, better accuracy, ~350MB
- **ViT-L/14**: Slowest, best accuracy, ~770MB

## How It Works

### Step-by-Step Process

1. **Frame Extraction**: Extracts frames from the video (sampling rate configurable)
2. **Text Encoding**: Converts your text prompt into a semantic embedding
3. **Frame Matching**: 
   - Encodes each frame into the same embedding space
   - Calculates cosine similarity between prompt and frame
   - Filters frames above confidence threshold
4. **Segment Detection**: Groups matching frames into continuous segments
5. **Merging**: Combines nearby segments into coherent clips
6. **Clip Creation**: Uses FFmpeg to extract and save final clips

### Example Flow

```
Input Video (60 seconds)
    ↓
Extract frames (every 2 frames) → 900 frames
    ↓
Match to "person jumping":
    - Frame 50: 0.45 ✓
    - Frame 51: 0.52 ✓
    - Frame 52: 0.48 ✓
    - Frame 100: 0.18 ✗
    - Frame 750: 0.53 ✓
    ↓
Find continuous segments:
    - Segment 1: Frames 50-52 (person jumping)
    - Segment 2: Frame 750 (another person jumping)
    ↓
Extract clips:
    - clip_01.mp4 (2 seconds)
    - clip_02.mp4 (0.3 seconds)
    ↓
Output → output/clips_20240128_120345/
```

## Output Structure

```
output/
├── clips_20240128_120345/
│   ├── clip_01.mp4  (best matching segment)
│   ├── clip_02.mp4  (second best segment)
│   └── clip_03.mp4  (etc.)
└── other_clips/
    └── ...
```

Clips are sorted by average confidence score (highest confidence first).

## Performance Tips

1. **GPU Acceleration**: Uses CUDA automatically if available (10-20x faster)
   ```bash
   # Check GPU usage
   nvidia-smi
   ```

2. **Sampling Rate**: Balance between speed and accuracy
   - `-s 1`: Every frame (most accurate, slowest)
   - `-s 2`: Every 2nd frame (default, balanced)
   - `-s 5`: Every 5th frame (faster, less accurate)

3. **Threshold**: Adjust for more/fewer clips
   - Lower (0.15): Find more clips, lower confidence
   - Default (0.25): Balanced
   - Higher (0.35+): Only very confident matches

4. **Model Size**: Choose based on your hardware
   - ViT-B/32: ~8GB VRAM, ~2 seconds per frame
   - ViT-B/16: ~12GB VRAM, ~3 seconds per frame
   - ViT-L/14: ~16GB+ VRAM, ~5 seconds per frame

## Typical Workflow

```bash
# 1. Put video in input folder
cp ~/Downloads/my_video.mp4 input/

# 2. Run extraction
python main.py -p "people laughing"

# 3. Check output
ls output/clips_*/

# 4. Fine-tune if needed (adjust threshold or sampling)
python main.py -p "people laughing" -t 0.30 -s 1 -o "stricter_match"
```

## Limitations & Considerations

1. **Computational Cost**: CLIP inference is GPU-intensive
   - 1-minute video: ~30 seconds (GPU), ~5 minutes (CPU)
   - Larger videos scale linearly with duration

2. **Accuracy**: Depends on text clarity
   - ✓ Good: "person running", "car driving", "sunset"
   - ✗ Poor: "thing happening", "interesting moment"

3. **Context Loss**: Frame-by-frame matching loses temporal context
   - Mitigated by merging nearby segments

4. **Model Knowledge**: CLIP knows about ~400M concepts from training
   - Works great for common objects/actions
   - May struggle with very specific or technical concepts

## Troubleshooting

### No clips found
- Lower the threshold: `-t 0.15`
- Be more specific with text: "person jumping" vs "person"
- Extract more frames: `-s 1`

### Too many clips (low quality)
- Raise the threshold: `-t 0.35`
- Increase minimum clip length in config.py

### Out of memory (GPU)
- Use smaller model: Change `CLIP_MODEL_NAME` to "ViT-B/32"
- Extract fewer frames: `-s 5`

### FFmpeg not found
- Install FFmpeg:
  ```bash
  # Ubuntu/Debian
  sudo apt-get install ffmpeg
  
  # macOS
  brew install ffmpeg
  ```

### Slow performance
- Use GPU: Install CUDA for your system
- Reduce sampling: `-s 5` or `-s 10`
- Use faster model: "ViT-B/32" in config

## Project Structure

```
video_clipper/
├── main.py                 # Entry point
├── config.py              # Configuration settings
├── video_processor.py     # Video frame extraction & clip creation
├── clip_matcher.py        # CLIP-based matching logic
├── requirements.txt       # Python dependencies
├── input/                 # Place videos here
├── output/                # Extracted clips saved here
└── temp_frames/           # Temporary frame storage
```

## Advanced: Custom Prompts

CLIP works best with descriptive prompts:

```python
# Good prompts
"person jumping"
"sunset over mountains"
"car driving on highway"
"people dancing together"

# Less specific
"action"
"scene"
"something interesting"
```

### Combining Concepts
```bash
python main.py -p "person jumping and laughing"
python main.py -p "car with headlights on at night"
python main.py -p "sunset reflecting on water"
```

## Future Enhancements

Possible improvements:
- Keyframe detection for smarter sampling
- Multi-prompt matching (find scenes with multiple elements)
- Scene boundary detection
- Interactive UI for threshold tuning
- Batch processing multiple videos
- Real-time streaming support

## License

This project uses OpenAI's CLIP model (MIT license).

## References

- CLIP Paper: https://arxiv.org/abs/2103.14030
- OpenAI CLIP: https://github.com/openai/CLIP
- FFmpeg: https://ffmpeg.org/
