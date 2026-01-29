"""Main application script for video clipper using YOLO World models."""

import os
import sys
from pathlib import Path
import argparse
from datetime import datetime

from video_processor import VideoProcessor
from yolo_matcher import YOLOWorldMatcher
import config_yolo as config


def find_video_in_input_folder():
    """Find the first video file in the input folder."""
    input_path = Path(config.INPUT_FOLDER)
    
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm'}
    
    for file in input_path.glob('*'):
        if file.suffix.lower() in video_extensions:
            return str(file)
    
    return None


def process_video_yolo(video_path, text_prompt, output_name=None, debug=False, conf_threshold=0.3):
    """
    Process a video and extract clips matching the text prompt using YOLO World.
    
    Args:
        video_path: Path to the input video
        text_prompt: Text description of what to find in the video (comma-separated object classes)
        output_name: Custom name for output clips (optional)
        debug: Enable debug output with detailed detection information
        conf_threshold: Confidence threshold for YOLO detections (0.0-1.0, typical: 0.3-0.5)
    """
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at {video_path}")
        return
    
    print(f"\n{'='*60}")
    print(f"Video Clipper - YOLO World Text-based Video Extraction")
    print(f"{'='*60}")
    print(f"Video: {Path(video_path).name}")
    print(f"Prompt: {text_prompt}")
    print(f"{'='*60}\n")
    
    # Initialize processors
    video_processor = VideoProcessor(temp_frames_folder=config.TEMP_FRAMES_FOLDER)
    yolo_matcher = YOLOWorldMatcher(
        model_name=config.YOLO_MODEL_NAME,
        device=config.DEVICE
    )
    
    # Get video info
    video_info = video_processor.get_video_info(video_path)
    print(f"Video Info:")
    print(f"  Duration: {video_info['duration_seconds']:.2f} seconds")
    print(f"  Resolution: {video_info['width']}x{video_info['height']}")
    print(f"  FPS: {video_info['fps']}")
    print(f"  Total Frames: {video_info['total_frames']}\n")
    
    # Use chunked processing for memory efficiency
    total_sampled_frames = video_info['total_frames'] // config.FPS_SAMPLING
    print(f"Processing ~{total_sampled_frames} sampled frames (every {config.FPS_SAMPLING} frames)...")
    print(f"Note: Will search ALL nearby frames for precise boundaries\n")
    
    # Cache text prompt for later boundary refinement
    yolo_matcher.set_text_embedding_cache(text_prompt)
    
    # Create frame generator (memory efficient)
    frame_generator = video_processor.extract_frames_generator(
        video_path,
        fps_sampling=config.FPS_SAMPLING
    )
    
    # Match frames using chunked processing
    matching_frames, score_stats = yolo_matcher.match_frames_to_text_chunked(
        frame_generator,
        text_prompt,
        threshold=conf_threshold,
        total_frames=total_sampled_frames,
        use_adaptive=config.USE_ADAPTIVE_THRESHOLD,
        adaptive_percentile=config.ADAPTIVE_PERCENTILE,
        debug=debug
    )
    
    if not matching_frames:
        print("\nNo matching frames found.")
        print(f"Suggestion: The highest confidence was {score_stats['max']:.3f}.")
        print(f"Try lowering threshold below {score_stats['max']:.3f} or use --adaptive mode.")
        return
    
    print(f"\nMatching frames found:")
    for i, (frame_num, score) in enumerate(matching_frames[:10]):
        print(f"  {i+1}. Frame {frame_num} - Confidence: {score:.3f}")
    if len(matching_frames) > 10:
        print(f"  ... and {len(matching_frames) - 10} more")
    
    # Find continuous segments
    min_frames = config.MIN_CLIP_LENGTH_FRAMES
    segments = yolo_matcher.find_continuous_segments(matching_frames, min_frames)
    
    if not segments:
        print(f"\nNo continuous segments found (minimum {min_frames} frames required)")
        print(f"Try: 1) Lower MIN_CLIP_LENGTH_FRAMES, 2) Lower threshold, or 3) Different prompt")
        return
    
    # Refine boundaries by checking nearby frames
    if config.REFINE_BOUNDARIES:
        segments = yolo_matcher.refine_segment_boundaries(
            video_path,
            segments,
            threshold=config.REFINE_SEARCH_THRESHOLD,
            search_window=config.REFINEMENT_SEARCH_WINDOW,
            video_processor=video_processor,
            score_stats=score_stats
        )
    
    # Sort segments by average score (best first)
    segments.sort(key=lambda x: x[2], reverse=True)
    
    # Optionally limit to top K segments
    original_count = len(segments)
    if config.MAX_CLIPS is not None:
        segments = yolo_matcher.get_top_k_segments(segments, config.MAX_CLIPS)
        if original_count > len(segments):
            print(f"\nLimited to top {config.MAX_CLIPS} segments (out of {original_count} found)")
    
    print(f"\nIdentified {len(segments)} clip segment(s):")
    for i, (start, end, score) in enumerate(segments):
        duration = (end - start) / video_info['fps']
        print(f"  {i+1}. Frames {start}-{end} ({duration:.2f}s) - Avg Confidence: {score:.3f}")
    
    # Merge overlapping/nearby segments
    frame_ranges = [(s[0], s[1]) for s in segments]
    merged_ranges = video_processor.merge_clip_ranges(frame_ranges, min_gap_frames=config.SEGMENT_MERGE_GAP)
    
    if len(merged_ranges) < len(segments):
        print(f"\nMerged nearby segments: {len(segments)} → {len(merged_ranges)} final clip(s)\n")
    else:
        print(f"\nFinal clips: {len(merged_ranges)}\n")
    
    # Create output clips
    if output_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_name = f"clips_yolo_{timestamp}"
    
    output_dir = Path(config.OUTPUT_FOLDER) / output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    clips_created = 0
    clip_files = []
    
    for i, (start_frame, end_frame) in enumerate(merged_ranges, 1):
        output_file = output_dir / f"clip_{i:02d}.mp4"
        
        print(f"Creating clip {i}/{len(merged_ranges)}: {output_file.name}...", end=" ")
        
        success = video_processor.create_clip_from_frames(
            video_path,
            start_frame,
            end_frame,
            str(output_file),
            fps=video_info['fps']
        )
        
        if success:
            duration = (end_frame - start_frame) / video_info['fps']
            print(f"✓ ({duration:.2f}s)")
            clips_created += 1
            clip_files.append(str(output_file))
        else:
            print("✗ Failed")
    
    # Concatenate all clips into a single video if requested
    if config.CREATE_SINGLE_VIDEO and clip_files:
        final_output = output_dir / "final_video.mp4"
        success = video_processor.concatenate_clips(clip_files, str(final_output))
        
        if success:
            # Calculate total duration
            total_duration = sum((merged_ranges[i][1] - merged_ranges[i][0]) / video_info['fps'] 
                               for i in range(len(merged_ranges)))
            
            # Optionally remove individual clips
            if not config.KEEP_INDIVIDUAL_CLIPS:
                print(f"\nRemoving individual clip files...")
                for clip_file in clip_files:
                    try:
                        os.remove(clip_file)
                    except Exception as e:
                        print(f"Warning: Could not remove {clip_file}: {e}")
            
            print(f"\n{'='*60}")
            print(f"Complete! Created final video from {clips_created} segment(s)")
            print(f"Total duration: {total_duration:.2f}s")
            print(f"Output file: {final_output}")
            print(f"{'='*60}\n")
        else:
            print(f"\n{'='*60}")
            print(f"Created {clips_created} individual clip(s)")
            print(f"Output directory: {output_dir}")
            print(f"{'='*60}\n")
    else:
        print(f"\n{'='*60}")
        print(f"Complete! Created {clips_created} clip(s)")
        print(f"Output directory: {output_dir}")
        print(f"{'='*60}\n")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Extract video clips matching a text prompt using YOLO World"
    )
    parser.add_argument(
        "-v", "--video",
        help="Path to input video (if not provided, searches input/ folder)",
        default=None
    )
    parser.add_argument(
        "-p", "--prompt",
        help="Text description of what to find in the video (comma-separated, e.g., 'person, dog, car')",
        required=True
    )
    parser.add_argument(
        "-o", "--output",
        help="Custom name for output folder",
        default=None
    )
    parser.add_argument(
        "-t", "--threshold",
        help="YOLO detection confidence threshold (0.2-0.5 typical, higher=stricter). Ignored if --adaptive is used.",
        type=float,
        default=config.YOLO_CONFIDENCE_THRESHOLD
    )
    parser.add_argument(
        "-s", "--sampling",
        help="Process every Nth frame (e.g., 2 = every 2nd frame, 5 = every 5th frame)",
        type=int,
        default=config.FPS_SAMPLING
    )
    parser.add_argument(
        "-k", "--top-k",
        help="Extract only top K best clips (e.g., -k 5 for best 5 clips)",
        type=int,
        default=config.MAX_CLIPS
    )
    parser.add_argument(
        "--adaptive",
        help="Use adaptive thresholding based on score distribution",
        action="store_true",
        default=config.USE_ADAPTIVE_THRESHOLD
    )
    parser.add_argument(
        "--no-adaptive",
        help="Disable adaptive thresholding (use fixed threshold)",
        action="store_true"
    )
    parser.add_argument(
        "--debug",
        help="Show detailed detection information for debugging",
        action="store_true"
    )
    
    args = parser.parse_args()
    
    # Update config with command line arguments
    threshold = args.threshold
    config.FPS_SAMPLING = args.sampling
    if args.top_k is not None:
        config.MAX_CLIPS = args.top_k
    if args.no_adaptive:
        config.USE_ADAPTIVE_THRESHOLD = False
    elif args.adaptive:
        config.USE_ADAPTIVE_THRESHOLD = True
    
    # Find video
    video_path = args.video
    if video_path is None:
        video_path = find_video_in_input_folder()
        if video_path is None:
            print(f"Error: No video found in {config.INPUT_FOLDER} folder")
            print("Please place a video file in the input/ folder or specify with -v")
            sys.exit(1)
    
    # Process video
    process_video_yolo(video_path, args.prompt, output_name=args.output, debug=args.debug, conf_threshold=threshold)


if __name__ == "__main__":
    main()
