#!/usr/bin/env python3
"""
XCLIP-based Video Clipper
Main entry point for extracting video segments based on text prompts using XCLIP
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime
import numpy as np
import config_xclip as config
from video_processor_xclip import VideoProcessorXCLIP
from xclip_matcher import XCLIPMatcher


def print_banner():
    """Print application banner"""
    print("=" * 70)
    print("XCLIP Video Clipper - AI-Powered Video Segment Extraction")
    print("=" * 70)
    print()


def validate_inputs(video_path: str, text_prompt: str) -> bool:
    """
    Validate input parameters
    
    Args:
        video_path: Path to video file
        text_prompt: Text prompt for matching
        
    Returns:
        True if inputs are valid, False otherwise
    """
    # Check video file exists
    if not Path(video_path).exists():
        print(f"Error: Video file not found: {video_path}")
        return False
    
    # Check video file extension
    valid_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']
    if Path(video_path).suffix.lower() not in valid_extensions:
        print(f"Error: Invalid video file format. Supported: {', '.join(valid_extensions)}")
        return False
    
    # Check text prompt
    if not text_prompt or len(text_prompt.strip()) == 0:
        print("Error: Text prompt cannot be empty")
        return False
    
    return True


def process_video(video_path: str, text_prompt: str, output_dir: str = None, use_chunks: bool = False) -> list[str]:
    """
    Process video and extract matching segments
    
    Args:
        video_path: Path to input video file
        text_prompt: Text description to match
        output_dir: Output directory (optional)
        use_chunks: If True, process large video in temporal chunks
        
    Returns:
        List of paths to extracted clip files
    """
    # Create output directory
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(config.OUTPUT_BASE_DIR) / f"clips_xclip_{timestamp}"
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Output directory: {output_dir}")
    print()
    
    # Initialize XCLIP matcher
    print("Initializing XCLIP model...")
    matcher = XCLIPMatcher()
    print()
    
    # Process video
    extracted_clips = []
    
    with VideoProcessorXCLIP(video_path) as processor:
        # Check video duration and decide on chunking strategy
        video_duration = processor.duration
        should_use_chunks = use_chunks or (video_duration > 120)  # Auto-chunk if > 2 minutes
        
        if should_use_chunks and video_duration > 120:
            print(f"Large video detected ({video_duration:.0f}s) - using chunked processing")
            print()
            
            # Process in temporal chunks
            chunk_duration = 30  # seconds
            num_chunks = int(np.ceil(video_duration / chunk_duration))
            
            print(f"Processing in {num_chunks} chunks of {chunk_duration}s each")
            print()
            
            all_matching_segments = []
            
            for chunk_idx in range(num_chunks):
                chunk_start = chunk_idx * chunk_duration
                chunk_end = min((chunk_idx + 1) * chunk_duration, video_duration)
                
                print(f"[Chunk {chunk_idx + 1}/{num_chunks}] Processing {chunk_start:.0f}s - {chunk_end:.0f}s")
                
                # Extract frames for this chunk
                frames = processor.extract_frames_at_fps(config.FRAMES_PER_SECOND)
                
                # Filter frames to this chunk
                chunk_frames = [(t, f) for t, f in frames if chunk_start <= t < chunk_end]
                
                if not chunk_frames:
                    print(f"  No frames in this chunk, skipping")
                    continue
                
                # Create video clips for this chunk
                video_clips = processor.create_video_clips_from_frames(chunk_frames)
                
                # Find matching segments in this chunk
                matching_segments = matcher.find_matching_segments(video_clips, text_prompt)
                all_matching_segments.extend(matching_segments)
                
                print(f"  ✓ Chunk complete - Found {len(matching_segments)} matches")
                print()
                
                # Clean up to free memory
                del frames, chunk_frames, video_clips, matching_segments
                import gc
                gc.collect()
        else:
            # Standard processing for small videos
            # Extract frames at reduced fps (2 fps as requested)
            frames = processor.extract_frames_at_fps(config.FRAMES_PER_SECOND)
            
            # Create video clips for XCLIP
            video_clips = processor.create_video_clips(frames)
            
            # Find matching segments
            all_matching_segments = matcher.find_matching_segments(video_clips, text_prompt)
        
        if not all_matching_segments:
            print("\nNo matching segments found!")
            print(f"Try lowering the similarity threshold (current: {config.SIMILARITY_THRESHOLD})")
            return []
        
        # Merge overlapping segments
        merged_segments = matcher.merge_overlapping_segments(all_matching_segments)
        
        # Filter by duration
        filtered_segments = matcher.filter_by_duration(merged_segments)
        
        if not filtered_segments:
            print("\nNo segments match the duration criteria!")
            print(f"Duration range: {config.MIN_CLIP_LENGTH}s - {config.MAX_CLIP_LENGTH}s")
            return []
        
        # Extract clips
        print(f"\nExtracting {len(filtered_segments)} clips...")
        print()
        
        for idx, (start_time, end_time, score) in enumerate(filtered_segments, 1):
            duration = end_time - start_time
            output_path = output_dir / f"clip_{idx:03d}_score_{score:.3f}.mp4"
            
            print(f"Clip {idx}/{len(filtered_segments)}:")
            print(f"  Time: {start_time:.1f}s - {end_time:.1f}s ({duration:.1f}s)")
            print(f"  Score: {score:.3f}")
            print(f"  Output: {output_path.name}")
            
            processor.extract_clip_segment(start_time, end_time, str(output_path))
            extracted_clips.append(str(output_path))
            
            print(f"  ✓ Saved")
            print()
    
    return extracted_clips


def main():
    """Main entry point"""
    print_banner()
    
    # Parse arguments
    parser = argparse.ArgumentParser(
        description='Extract video segments matching text prompts using XCLIP',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main_xclip.py video.mp4 "a person playing basketball"
  python main_xclip.py video.mp4 "sunset over the ocean" --output custom_clips
  python main_xclip.py video.mp4 "dog running" --threshold 0.3

Configuration:
  Edit config_xclip.py to adjust:
  - Frame sampling rate (default: 2 fps)
  - Similarity threshold
  - Clip duration limits
  - Model selection
        """
    )
    
    parser.add_argument('video', help='Path to input video file')
    parser.add_argument('prompt', help='Text prompt describing what to find')
    parser.add_argument('--output', '-o', help='Output directory for clips')
    parser.add_argument('--threshold', '-t', type=float, 
                       help=f'Similarity threshold (default: {config.SIMILARITY_THRESHOLD})')
    parser.add_argument('--fps', type=float,
                       help=f'Frame sampling rate (default: {config.FRAMES_PER_SECOND})')
    parser.add_argument('--chunks', action='store_true',
                       help='Force chunked processing for large videos (auto-enabled for videos >2 min)')
    
    args = parser.parse_args()
    
    # Override config if specified
    if args.threshold is not None:
        config.SIMILARITY_THRESHOLD = args.threshold
        print(f"Using custom similarity threshold: {config.SIMILARITY_THRESHOLD}")
    
    if args.fps is not None:
        config.FRAMES_PER_SECOND = args.fps
        print(f"Using custom frame sampling rate: {config.FRAMES_PER_SECOND} fps")
    
    # Validate inputs
    if not validate_inputs(args.video, args.prompt):
        sys.exit(1)
    
    # Process video
    try:
        print(f"Video: {args.video}")
        print(f"Prompt: '{args.prompt}'")
        print()
        
        extracted_clips = process_video(args.video, args.prompt, args.output, use_chunks=args.chunks)
        
        # Print summary
        print("=" * 70)
        print("Processing Complete!")
        print("=" * 70)
        print(f"Total clips extracted: {len(extracted_clips)}")
        
        if extracted_clips:
            print("\nExtracted clips:")
            for clip_path in extracted_clips:
                print(f"  • {clip_path}")
        
        print()
        
    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
