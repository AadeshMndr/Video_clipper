"""
XCLIP-based Video Matcher
Uses Microsoft's XCLIP model for video-text similarity matching
"""

import torch
import numpy as np
from transformers import XCLIPModel, XCLIPProcessor
from typing import List, Tuple, Dict
import config_xclip as config


class XCLIPMatcher:
    """
    Handles video-text matching using XCLIP model
    """
    
    def __init__(self):
        """Initialize XCLIP model and processor"""
        print(f"Loading XCLIP model: {config.XCLIP_MODEL_NAME}")
        self.device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Load model and processor
        self.model = XCLIPModel.from_pretrained(config.XCLIP_MODEL_NAME)
        self.processor = XCLIPProcessor.from_pretrained(config.XCLIP_MODEL_NAME)
        self.model.to(self.device)
        self.model.eval()
        
        # Force return_dict mode for vision model
        self.model.vision_model.config.return_dict = True
        
        print("XCLIP model loaded successfully")
    
    def get_video_embedding(self, frames: List) -> torch.Tensor:
        """
        Get video embedding for a sequence of frames
        
        Args:
            frames: List of frames (PIL Images or numpy arrays) representing a video clip
            
        Returns:
            Video embedding tensor
        """
        # Convert PIL Images to numpy arrays and normalize
        frames_np = []
        for frame in frames:
            if hasattr(frame, 'convert'):  # PIL Image
                frame_np = np.array(frame)
            else:
                frame_np = frame
            # Ensure RGB format (H, W, C)
            if frame_np.shape[-1] != 3:
                raise ValueError(f"Expected RGB image, got shape {frame_np.shape}")
            frames_np.append(frame_np)
        
        # Convert to tensor format: (num_frames, height, width, channels) -> (num_frames, channels, height, width)
        frames_tensor = torch.stack([torch.from_numpy(f).permute(2, 0, 1).float() / 255.0 for f in frames_np])
        
        # Resize to model input size (224x224)
        frames_tensor = torch.nn.functional.interpolate(
            frames_tensor,
            size=(224, 224),
            mode='bilinear',
            align_corners=False
        )
        
        # Normalize using ImageNet stats (XCLIP expects normalized inputs)
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
        frames_tensor = (frames_tensor - mean) / std
        
        # XCLIP processes frames individually through vision encoder
        frames_tensor = frames_tensor.to(self.device)
        
        # Get video features
        with torch.no_grad():
            # Process through vision encoder (each frame separately)
            vision_outputs = self.model.vision_model(pixel_values=frames_tensor, return_dict=True)
            
            # Get pooled output for all frames
            image_embeds = vision_outputs.pooler_output  # (num_frames, hidden_size)
            
            # Average across frames to get video representation
            video_embeds = image_embeds.mean(dim=0, keepdim=True)  # (1, hidden_size)
            
            # Project to common embedding space
            video_features = self.model.visual_projection(video_embeds)
            
            # Normalize features
            video_features = video_features / video_features.norm(dim=-1, keepdim=True)
        
        return video_features
    
    def get_text_embedding(self, text: str) -> torch.Tensor:
        """
        Get text embedding for a text prompt
        
        Args:
            text: Text prompt to encode
            
        Returns:
            Text embedding tensor
        """
        inputs = self.processor(
            text=[text],
            return_tensors="pt",
            padding=True
        )
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Get text features
        with torch.no_grad():
            text_features = self.model.get_text_features(**inputs)
            # Normalize features
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        return text_features
    
    def compute_similarity(self, 
                          video_embedding: torch.Tensor, 
                          text_embedding: torch.Tensor) -> float:
        """
        Compute cosine similarity between video and text embeddings
        
        Args:
            video_embedding: Video embedding tensor
            text_embedding: Text embedding tensor
            
        Returns:
            Similarity score (0-1)
        """
        # Compute cosine similarity
        similarity = torch.matmul(video_embedding, text_embedding.T)
        return similarity.item()
    
    def find_matching_segments(self, 
                               video_clips: List[Dict], 
                               text_prompt: str) -> List[Tuple[float, float, float]]:
        """
        Find video segments that match the text prompt
        
        Args:
            video_clips: List of dictionaries containing:
                - 'frames': List of frames for the clip
                - 'start_time': Start time in seconds
                - 'end_time': End time in seconds
            text_prompt: Text description to match
            
        Returns:
            List of tuples (start_time, end_time, similarity_score) for matching segments
        """
        print(f"\nFinding segments matching: '{text_prompt}'")
        text_embedding = self.get_text_embedding(text_prompt)
        
        matches = []
        
        # Process clips in batches for efficiency
        for i in range(0, len(video_clips), config.BATCH_SIZE):
            batch_clips = video_clips[i:i + config.BATCH_SIZE]
            
            for clip_info in batch_clips:
                frames = clip_info['frames']
                start_time = clip_info['start_time']
                end_time = clip_info['end_time']
                
                # Get video embedding
                video_embedding = self.get_video_embedding(frames)
                
                # Compute similarity
                similarity = self.compute_similarity(video_embedding, text_embedding)
                
                if config.VERBOSE:
                    print(f"  Clip {start_time:.1f}s - {end_time:.1f}s: similarity = {similarity:.3f}")
                
                # Add to matches if above threshold
                if similarity >= config.SIMILARITY_THRESHOLD:
                    matches.append((start_time, end_time, similarity))
        
        # Sort by similarity score (highest first)
        matches.sort(key=lambda x: x[2], reverse=True)
        
        print(f"\nFound {len(matches)} matching segments above threshold {config.SIMILARITY_THRESHOLD}")
        
        return matches
    
    def merge_overlapping_segments(self, 
                                   segments: List[Tuple[float, float, float]]) -> List[Tuple[float, float, float]]:
        """
        Merge overlapping or nearby segments
        
        Args:
            segments: List of (start_time, end_time, score) tuples
            
        Returns:
            Merged list of segments
        """
        if not segments:
            return []
        
        # Sort by start time
        sorted_segments = sorted(segments, key=lambda x: x[0])
        merged = [sorted_segments[0]]
        
        for current in sorted_segments[1:]:
            last_merged = merged[-1]
            
            # Check if segments should be merged
            if current[0] <= last_merged[1] + config.MERGE_THRESHOLD:
                # Merge: extend end time and use max score
                new_end = max(last_merged[1], current[1])
                new_score = max(last_merged[2], current[2])
                merged[-1] = (last_merged[0], new_end, new_score)
            else:
                merged.append(current)
        
        print(f"Merged {len(segments)} segments into {len(merged)} segments")
        
        return merged
    
    def filter_by_duration(self, 
                          segments: List[Tuple[float, float, float]]) -> List[Tuple[float, float, float]]:
        """
        Filter segments by minimum and maximum duration
        
        Args:
            segments: List of (start_time, end_time, score) tuples
            
        Returns:
            Filtered list of segments
        """
        filtered = []
        
        for start, end, score in segments:
            duration = end - start
            
            if config.MIN_CLIP_LENGTH <= duration <= config.MAX_CLIP_LENGTH:
                filtered.append((start, end, score))
            elif config.VERBOSE:
                print(f"  Filtered out segment {start:.1f}s-{end:.1f}s (duration: {duration:.1f}s)")
        
        print(f"Filtered to {len(filtered)} segments within duration limits")
        
        return filtered
