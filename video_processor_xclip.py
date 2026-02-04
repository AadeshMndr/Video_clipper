"""
Video Processor for XCLIP-based Video Clipper
Handles video frame extraction and clip generation
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
import config_xclip as config
from PIL import Image


class VideoProcessorXCLIP:
    """
    Handles video processing for XCLIP model
    """
    
    def __init__(self, video_path: str):
        """
        Initialize video processor
        
        Args:
            video_path: Path to input video file
        """
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        # Get video properties
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = self.total_frames / self.fps
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"\nVideo Properties:")
        print(f"  Duration: {self.duration:.2f} seconds")
        print(f"  FPS: {self.fps:.2f}")
        print(f"  Total Frames: {self.total_frames}")
        print(f"  Resolution: {self.width}x{self.height}")
        print(f"  Sampling at: {config.FRAMES_PER_SECOND} fps")
    
    def extract_frames_at_fps(self, target_fps: float = None) -> List[Tuple[float, np.ndarray]]:
        """
        Extract frames from video at specified fps using generator (memory safe)
        
        Args:
            target_fps: Target frames per second (defaults to config.FRAMES_PER_SECOND)
            
        Returns:
            List of tuples (timestamp, frame) where frame is a numpy array
        """
        if target_fps is None:
            target_fps = config.FRAMES_PER_SECOND
        
        frames = []
        frame_interval = int(self.fps / target_fps)
        
        print(f"\nExtracting frames (every {frame_interval} frames)...")
        
        frame_count = 0
        extracted_count = 0
        
        while True:
            ret, frame = self.cap.read()
            
            if not ret:
                break
            
            # Extract frame at specified interval
            if frame_count % frame_interval == 0:
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                timestamp = frame_count / self.fps
                frames.append((timestamp, frame_rgb))
                extracted_count += 1
            
            frame_count += 1
            
            if extracted_count % 100 == 0 and config.VERBOSE:
                print(f"  Extracted {extracted_count} frames...")
        
        print(f"Extracted {len(frames)} frames from video")
        
        # Reset video capture
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        return frames

    def extract_frames_generator(self, target_fps: float = None):
        """
        Generator that yields frames one at a time (memory efficient)
        
        Args:
            target_fps: Target frames per second
            
        Yields:
            Tuples of (timestamp, frame)
        """
        if target_fps is None:
            target_fps = config.FRAMES_PER_SECOND
        
        frame_interval = int(self.fps / target_fps)
        frame_count = 0
        
        # Reset to start
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        while True:
            ret, frame = self.cap.read()
            
            if not ret:
                break
            
            if frame_count % frame_interval == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                timestamp = frame_count / self.fps
                yield (timestamp, frame_rgb)
            
            frame_count += 1
        
        # Reset to start for next iteration
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    def create_video_clips(self, frames: List[Tuple[float, np.ndarray]]) -> List[Dict]:
        """
        Create overlapping video clips for XCLIP processing
        
        Args:
            frames: List of (timestamp, frame) tuples
            
        Returns:
            List of dictionaries containing clip information
        """
        clips = []
        clip_duration = config.VIDEO_CLIP_DURATION
        num_frames_per_clip = config.NUM_FRAMES_PER_CLIP
        step_seconds = config.SLIDING_WINDOW_STEP
        
        print(f"\nCreating video clips:")
        print(f"  Clip duration: {clip_duration}s")
        print(f"  Frames per clip: {num_frames_per_clip}")
        print(f"  Sliding window step: {step_seconds}s")
        
        if not frames:
            return clips
        
        # Calculate frames per clip based on our sampling rate
        frames_in_clip_duration = int(clip_duration * config.FRAMES_PER_SECOND)
        step_frames = int(step_seconds * config.FRAMES_PER_SECOND)
        
        for i in range(0, len(frames), step_frames):
            # Get frames for this clip
            clip_frames_data = frames[i:i + frames_in_clip_duration]
            
            if len(clip_frames_data) < num_frames_per_clip:
                # Not enough frames for a full clip
                break
            
            # Sample frames uniformly to get exactly num_frames_per_clip frames
            indices = np.linspace(0, len(clip_frames_data) - 1, num_frames_per_clip, dtype=int)
            selected_frames = [clip_frames_data[idx][1] for idx in indices]
            
            # Convert to PIL Images (XCLIP expects PIL Images)
            pil_frames = [Image.fromarray(frame) for frame in selected_frames]
            
            start_time = clip_frames_data[0][0]
            end_time = clip_frames_data[-1][0]
            
            clip_info = {
                'frames': pil_frames,
                'start_time': start_time,
                'end_time': end_time,
                'num_frames': len(pil_frames)
            }
            
            clips.append(clip_info)
        
        print(f"Created {len(clips)} overlapping video clips")
        
        return clips
    
    def create_video_clips_from_frames(self, frames: List[Tuple[float, np.ndarray]]) -> List[Dict]:
        """
        Create overlapping video clips from a list of (timestamp, frame) tuples
        Same as create_video_clips but takes pre-extracted frames
        
        Args:
            frames: List of (timestamp, frame) tuples
            
        Returns:
            List of dictionaries containing clip information
        """
        clips = []
        clip_duration = config.VIDEO_CLIP_DURATION
        num_frames_per_clip = config.NUM_FRAMES_PER_CLIP
        step_seconds = config.SLIDING_WINDOW_STEP
        
        if not frames:
            return clips
        
        # Calculate frames per clip based on our sampling rate
        frames_in_clip_duration = int(clip_duration * config.FRAMES_PER_SECOND)
        step_frames = int(step_seconds * config.FRAMES_PER_SECOND)
        
        for i in range(0, len(frames), step_frames):
            # Get frames for this clip
            clip_frames_data = frames[i:i + frames_in_clip_duration]
            
            if len(clip_frames_data) < num_frames_per_clip:
                # Not enough frames for a full clip
                break
            
            # Sample frames uniformly to get exactly num_frames_per_clip frames
            indices = np.linspace(0, len(clip_frames_data) - 1, num_frames_per_clip, dtype=int)
            selected_frames = [clip_frames_data[idx][1] for idx in indices]
            
            # Convert to PIL Images (XCLIP expects PIL Images)
            pil_frames = [Image.fromarray(frame) for frame in selected_frames]
            
            start_time = clip_frames_data[0][0]
            end_time = clip_frames_data[-1][0]
            
            clip_info = {
                'frames': pil_frames,
                'start_time': start_time,
                'end_time': end_time,
                'num_frames': len(pil_frames)
            }
            
            clips.append(clip_info)
        
        return clips
    
    def extract_clip_segment(self, start_time: float, end_time: float, output_path: str):
        """
        Extract a specific segment from the video
        
        Args:
            start_time: Start time in seconds
            end_time: End time in seconds
            output_path: Path to save the extracted clip
        """
        # Reset to beginning
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        # Set start position
        start_frame = int(start_time * self.fps)
        end_frame = int(end_time * self.fps)
        
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        # Get codec info
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        
        # Create output path directory if it doesn't exist
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Create video writer
        out = cv2.VideoWriter(output_path, fourcc, self.fps, (self.width, self.height))
        
        current_frame = start_frame
        
        while current_frame < end_frame:
            ret, frame = self.cap.read()
            
            if not ret:
                break
            
            out.write(frame)
            current_frame += 1
        
        out.release()
        
        # Re-encode with ffmpeg for better compatibility and audio
        self._reencode_with_ffmpeg(output_path, start_time, end_time)
    
    def _reencode_with_ffmpeg(self, video_path: str, start_time: float, end_time: float):
        """
        Re-encode video with ffmpeg for better quality and audio
        
        Args:
            video_path: Path to video file
            start_time: Start time in seconds
            end_time: End time in seconds
        """
        import subprocess
        
        temp_path = video_path.replace('.mp4', '_temp.mp4')
        
        try:
            # Use ffmpeg to extract segment with audio
            cmd = [
                'ffmpeg',
                '-i', self.video_path,
                '-ss', str(start_time),
                '-to', str(end_time),
                '-c:v', config.VIDEO_CODEC,
                '-crf', str(config.VIDEO_QUALITY),
                '-c:a', config.AUDIO_CODEC,
                '-y',  # Overwrite output file
                temp_path
            ]
            
            subprocess.run(cmd, capture_output=True, check=True)
            
            # Replace original with re-encoded version
            import os
            os.replace(temp_path, video_path)
            
        except subprocess.CalledProcessError as e:
            print(f"Warning: ffmpeg re-encoding failed: {e}")
            # Keep the OpenCV-generated video
            if Path(temp_path).exists():
                Path(temp_path).unlink()
        except FileNotFoundError:
            print("Warning: ffmpeg not found. Using OpenCV-generated video.")
    
    def close(self):
        """Release video capture resources"""
        if self.cap:
            self.cap.release()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
