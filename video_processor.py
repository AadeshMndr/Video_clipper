"""Video processing utilities for extracting frames and creating clips."""

import cv2
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm
import subprocess


class VideoProcessor:
    """Handle video frame extraction and clip creation."""
    
    def __init__(self, temp_frames_folder="temp_frames"):
        self.temp_frames_folder = temp_frames_folder
    
    def extract_frames(self, video_path, fps_sampling=2):
        """
        Extract frames from video at specified sampling rate.
        DEPRECATED: This loads all frames into memory. Use extract_frames_generator() instead.
        
        Args:
            video_path: Path to the video file
            fps_sampling: Process every Nth frame
            
        Returns:
            List of (frame_array, frame_number) tuples
        """
        cap = cv2.VideoCapture(video_path)
        frames = []
        frame_count = 0
        
        print(f"Extracting frames from {Path(video_path).name}...")
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        with tqdm(total=total_frames // fps_sampling) as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_count % fps_sampling == 0:
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append((frame_rgb, frame_count))
                    pbar.update(1)
                
                frame_count += 1
        
        cap.release()
        print(f"Extracted {len(frames)} frames")
        return frames
    
    def extract_frames_generator(self, video_path, fps_sampling=2):
        """
        Extract frames from video using a generator to save memory.
        Yields frames one at a time instead of loading all into memory.
        
        Args:
            video_path: Path to the video file
            fps_sampling: Process every Nth frame (e.g., 2 = every 2nd frame)
            
        Yields:
            Tuples of (frame_array, frame_number)
        """
        cap = cv2.VideoCapture(video_path)
        frame_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_count % fps_sampling == 0:
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    yield (frame_rgb, frame_count)
                
                frame_count += 1
        finally:
            cap.release()
    
    def extract_single_frame(self, video_path, frame_number):
        """
        Extract a specific frame from video by frame number.
        
        Args:
            video_path: Path to the video file
            frame_number: The frame number to extract (0-indexed)
            
        Returns:
            Frame array in RGB format, or None if frame couldn't be extracted
        """
        cap = cv2.VideoCapture(video_path)
        
        try:
            # Seek to the specific frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ret, frame = cap.read()
            
            if not ret:
                return None
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return frame_rgb
        finally:
            cap.release()
    
    def get_video_fps(self, video_path):
        """Get FPS of the video."""
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        return fps
    
    def get_video_info(self, video_path):
        """Get video information (width, height, fps, total frames)."""
        cap = cv2.VideoCapture(video_path)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        
        return {
            "width": width,
            "height": height,
            "fps": fps,
            "total_frames": total_frames,
            "duration_seconds": total_frames / fps if fps > 0 else 0
        }
    
    def create_clip_from_frames(self, video_path, start_frame, end_frame, 
                                output_path, fps=None):
        """
        Create a video clip from a video using frame indices.
        
        Args:
            video_path: Path to source video
            start_frame: Starting frame number (0-indexed)
            end_frame: Ending frame number (inclusive)
            output_path: Path to save the clip
            fps: FPS to use (if None, uses source video fps)
        """
        cap = cv2.VideoCapture(video_path)
        
        if fps is None:
            fps = cap.get(cv2.CAP_PROP_FPS)
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Use ffmpeg for efficient video creation
        cap.release()
        
        # Use ffmpeg to extract and save the clip
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Calculate timestamps
        start_time = start_frame / fps
        end_time = end_frame / fps
        duration = end_time - start_time
        
        # Ensure even dimensions for h264 codec (required for compatibility)
        even_width = width if width % 2 == 0 else width - 1
        even_height = height if height % 2 == 0 else height - 1
        scale_filter = f"scale={even_width}:{even_height}"
        
        cmd = [
            'ffmpeg',
            '-i', video_path,
            '-ss', str(start_time),
            '-t', str(duration),
            '-vf', scale_filter,
            '-c:v', 'libx264',
            '-crf', '23',
            '-c:a', 'aac',
            output_path,
            '-y'  # Overwrite output file
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            return True
        except subprocess.CalledProcessError as e:
            print(f"Error creating clip: {e.stderr}")
            return False
        except FileNotFoundError:
            print("Error: FFmpeg not found. Please install FFmpeg.")
            return False
    
    def merge_clip_ranges(self, ranges, min_gap_frames=5):
        """
        Merge overlapping or nearby clip ranges.
        
        Args:
            ranges: List of (start_frame, end_frame) tuples
            min_gap_frames: Minimum gap between ranges to keep separate
            
        Returns:
            List of merged (start_frame, end_frame) tuples
        """
        if not ranges:
            return []
        
        # Sort ranges by start frame
        sorted_ranges = sorted(ranges, key=lambda x: x[0])
        merged = [sorted_ranges[0]]
        
        for current_start, current_end in sorted_ranges[1:]:
            last_start, last_end = merged[-1]
            
            # Check if ranges overlap or are close
            if current_start <= last_end + min_gap_frames:
                # Merge ranges
                merged[-1] = (last_start, max(last_end, current_end))
            else:
                # Add as separate range
                merged.append((current_start, current_end))
        
        return merged    
    def concatenate_clips(self, clip_paths, output_path):
        """
        Concatenate multiple video clips into a single video file.
        
        Args:
            clip_paths: List of paths to video clips to concatenate
            output_path: Path to save the concatenated video
            
        Returns:
            True if successful, False otherwise
        """
        if not clip_paths:
            print("No clips to concatenate")
            return False
        
        if len(clip_paths) == 1:
            # Just copy the single clip
            import shutil
            shutil.copy2(clip_paths[0], output_path)
            return True
        
        # Create temporary file list for ffmpeg concat
        import tempfile
        concat_file = tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False)
        
        try:
            # Write file list in ffmpeg concat format
            for clip_path in clip_paths:
                # Use absolute path and escape special characters
                abs_path = os.path.abspath(clip_path)
                concat_file.write(f"file '{abs_path}'\n")
            concat_file.close()
            
            # Use ffmpeg concat demuxer (fast, no re-encoding)
            cmd = [
                'ffmpeg',
                '-f', 'concat',
                '-safe', '0',
                '-i', concat_file.name,
                '-c', 'copy',  # Copy streams without re-encoding
                output_path,
                '-y'
            ]
            
            print(f"\nConcatenating {len(clip_paths)} clips into single video...")
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            print(f"✓ Created: {Path(output_path).name}")
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"Error concatenating clips: {e.stderr}")
            return False
        except Exception as e:
            print(f"Error: {e}")
            return False
        finally:
            # Clean up temporary file
            if os.path.exists(concat_file.name):
                os.unlink(concat_file.name)