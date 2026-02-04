# XCLIP Video Clipper

An AI-powered video clipper that uses Microsoft's XCLIP model to extract video segments matching text descriptions.

## Features

- **Video-Text Matching**: Uses XCLIP's deep video understanding to find segments matching text prompts
- **Efficient Frame Sampling**: Processes videos at 2 fps (configurable) to reduce processing time
- **Smart Segmentation**: Automatically merges overlapping segments and filters by duration
- **High-Quality Output**: Preserves video quality and audio in extracted clips

## Installation

### 1. Install System Dependencies

```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install ffmpeg

# macOS
brew install ffmpeg
```

### 2. Install Python Dependencies

```bash
pip install -r requirements_xclip.txt
```

For GPU acceleration (recommended):
```bash
# Install PyTorch with CUDA support
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Quick Start

### Basic Usage

```bash
python main_xclip.py path/to/video.mp4 "description of what to find"
```

### Examples

Extract segments with a person playing basketball:
```bash
python main_xclip.py input/sports.mp4 "a person playing basketball"
```

Find sunset scenes:
```bash
python main_xclip.py input/nature.mp4 "beautiful sunset over the ocean"
```

Extract clips with custom threshold:
```bash
python main_xclip.py input/video.mp4 "dog running in park" --threshold 0.3
```

Specify custom output directory:
```bash
python main_xclip.py input/video.mp4 "car chase scene" --output my_clips
```

## Configuration

Edit `config_xclip.py` to customize:

### Model Settings
- `XCLIP_MODEL_NAME`: Choose XCLIP model variant
  - `microsoft/xclip-base-patch32` (faster, default)
  - `microsoft/xclip-base-patch16` (better quality)
- `DEVICE`: Set to "cuda" for GPU or "cpu"

### Frame Sampling
- `FRAMES_PER_SECOND`: Frame extraction rate (default: 2 fps)
- `NUM_FRAMES_PER_CLIP`: Frames per XCLIP clip (default: 8)
- `VIDEO_CLIP_DURATION`: Duration of each analyzed clip (default: 8s)

### Matching Settings
- `SIMILARITY_THRESHOLD`: Minimum score to match (default: 0.25)
  - Lower = more results, potentially less accurate
  - Higher = fewer results, more accurate
- `MIN_CLIP_LENGTH`: Minimum clip duration in seconds (default: 3s)
- `MAX_CLIP_LENGTH`: Maximum clip duration in seconds (default: 30s)
- `MERGE_THRESHOLD`: Merge clips within N seconds (default: 2s)

### Performance
- `BATCH_SIZE`: Parallel clip processing (default: 4)
- `MAX_WORKERS`: Thread count (default: 4)

## How It Works

1. **Frame Extraction**: Video is sampled at 2 fps (configurable) to reduce processing overhead
2. **Clip Creation**: Frames are grouped into overlapping clips of 8 seconds each
3. **Video Embedding**: XCLIP generates embeddings for each video clip
4. **Text Embedding**: XCLIP generates embedding for your text prompt
5. **Similarity Matching**: Computes cosine similarity between video and text embeddings
6. **Segment Extraction**: Clips above threshold are merged and extracted

## Understanding XCLIP

XCLIP (Cross-Frame Modeling for Video-Text Retrieval) is a state-of-the-art model that:
- Understands temporal relationships in videos
- Matches video content with natural language descriptions
- Processes multiple frames together for context
- Achieves high accuracy on video-text retrieval tasks

## Output

Extracted clips are saved to `output/clips_xclip_TIMESTAMP/` with:
- Sequential numbering: `clip_001_score_0.456.mp4`
- Similarity scores in filename
- Original audio preserved
- High-quality video encoding

## Performance Tips

### For Faster Processing
1. Use GPU (set `DEVICE = "cuda"` in config)
2. Lower `FRAMES_PER_SECOND` (e.g., 1 fps)
3. Increase `SLIDING_WINDOW_STEP`
4. Use `microsoft/xclip-base-patch32` model

### For Better Accuracy
1. Use `microsoft/xclip-base-patch16` model
2. Increase `FRAMES_PER_SECOND` (e.g., 4 fps)
3. Lower `SLIDING_WINDOW_STEP`
4. Adjust `SIMILARITY_THRESHOLD` based on results

## Troubleshooting

### No matches found
- Lower `SIMILARITY_THRESHOLD` (try 0.2 or 0.15)
- Make prompt more general
- Check video actually contains described content

### Too many false positives
- Increase `SIMILARITY_THRESHOLD` (try 0.3 or 0.35)
- Make prompt more specific
- Adjust `MIN_CLIP_LENGTH`

### Out of memory
- Lower `BATCH_SIZE`
- Reduce `FRAMES_PER_SECOND`
- Use CPU instead of GPU
- Use patch32 instead of patch16 model

### Slow processing
- Enable GPU acceleration
- Reduce `FRAMES_PER_SECOND`
- Increase `SLIDING_WINDOW_STEP`
- Lower video resolution before processing

## Model Information

XCLIP models are from Microsoft Research:
- Paper: https://arxiv.org/abs/2208.02816
- Hugging Face: https://huggingface.co/microsoft/xclip-base-patch32

## Requirements

- Python 3.8+
- PyTorch 2.0+
- Transformers 4.30+
- OpenCV
- FFmpeg

For GPU: CUDA-capable GPU with 6GB+ VRAM recommended

## License

This application uses the XCLIP model which is licensed under MIT License.

## Tips for Best Results

1. **Be Specific**: "a golden retriever playing fetch" works better than "dog"
2. **Describe Actions**: XCLIP understands motion and activities
3. **Consider Context**: Include setting information when relevant
4. **Iterate**: Try different threshold values for your specific use case
5. **Check Samples**: Review extracted clips to tune your prompts

## Advanced Usage

### Custom Frame Sampling
```bash
python main_xclip.py video.mp4 "prompt" --fps 4
```

### Fine-tuning Threshold
```bash
python main_xclip.py video.mp4 "prompt" --threshold 0.28
```

### Batch Processing
Create a script to process multiple videos:
```python
from main_xclip import process_video

videos = ["video1.mp4", "video2.mp4"]
prompt = "person speaking to camera"

for video in videos:
    process_video(video, prompt)
```
