"""CLIP-based text-to-image matching for finding relevant video frames."""

import torch 
import clip
from PIL import Image
import numpy as np
from tqdm import tqdm


class CLIPMatcher:
    """Use OpenAI's CLIP model to match text prompts to video frames."""
    
    def __init__(self, model_name="ViT-B/32", device="cpu"):
        """
        Initialize CLIP model.
        
        Args:
            model_name: CLIP model variant (ViT-B/32, ViT-B/16, ViT-L/14, etc.)
            device: 'cuda' or 'cpu'
        """
        self.device = device
        print(f"Loading CLIP model {model_name} on {device}...")
        self.model, self.preprocess = clip.load(model_name, device=device)
        self.model.eval()
        print("Model loaded successfully")
    
    def encode_text(self, text_prompt):
        """
        Encode text prompt using CLIP.
        
        Args:
            text_prompt: Text description of what to find
            
        Returns:
            Normalized text embedding
        """
        with torch.no_grad():
            text_tokens = clip.tokenize(text_prompt).to(self.device)
            text_features = self.model.encode_text(text_tokens)
            text_features /= text_features.norm(dim=-1, keepdim=True)
        
        return text_features[0]
    
    def encode_frame(self, frame_array):
        """
        Encode a single frame using CLIP.
        
        Args:
            frame_array: numpy array of shape (H, W, 3) in RGB format
            
        Returns:
            Normalized image embedding
        """
        # Convert numpy array to PIL Image
        image = Image.fromarray(frame_array.astype(np.uint8))
        
        # Preprocess and encode
        with torch.no_grad():
            image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
            image_features = self.model.encode_image(image_tensor)
            image_features /= image_features.norm(dim=-1, keepdim=True)
        
        return image_features[0]
    
    def match_frames_to_text(self, frames, text_prompt, threshold=0.25):
        """
        Match all frames to a text prompt and return matching frame indices.
        DEPRECATED: Use match_frames_to_text_chunked() for better memory efficiency.
        
        Args:
            frames: List of (frame_array, frame_number) tuples
            text_prompt: Text description to match
            threshold: Confidence threshold (0.0-1.0) for matching
            
        Returns:
            List of (frame_number, confidence_score) for matching frames
        """
        # Encode text prompt once
        text_embedding = self.encode_text(text_prompt)
        
        matching_frames = []
        
        print(f"Matching {len(frames)} frames to '{text_prompt}'...")
        
        with tqdm(total=len(frames)) as pbar:
            for frame_array, frame_number in frames:
                # Encode frame
                image_embedding = self.encode_frame(frame_array)
                
                # Calculate similarity (cosine similarity between embeddings)
                similarity = torch.dot(text_embedding, image_embedding).item()
                
                # Normalize similarity to 0-1 range (cosine similarity is -1 to 1)
                normalized_score = (similarity + 1) / 2
                
                if normalized_score >= threshold:
                    matching_frames.append((frame_number, normalized_score))
                
                pbar.update(1)
        
        # Sort by confidence score
        matching_frames.sort(key=lambda x: x[1], reverse=True)
        
        print(f"Found {len(matching_frames)} matching frames")
        return matching_frames
    
    def match_frames_to_text_chunked(self, frame_generator, text_prompt, threshold=0.30, 
                                     total_frames=None, use_adaptive=False, adaptive_percentile=85,
                                     debug=False):
        """
        Match frames to text using chunked processing (memory efficient).
        Processes frames from a generator instead of loading all at once.
        
        Args:
            frame_generator: Generator yielding (frame_array, frame_number) tuples
            text_prompt: Text description to match
            threshold: CLIP similarity threshold (0.0-1.0, typical good matches: 0.25-0.35)
            total_frames: Optional total frame count for progress bar
            use_adaptive: If True, automatically determine threshold from score distribution
            adaptive_percentile: When adaptive, use top N percentile of scores (0-100)
            debug: If True, print detailed scoring information
            
        Returns:
            Tuple of (matching_frames, score_stats) where:
                - matching_frames: List of (frame_number, confidence_score) for matching frames
                - score_stats: Dict with score distribution statistics
        """
        # Encode text prompt once
        text_embedding = self.encode_text(text_prompt)
        
        all_scores = []  # Store all scores for analytics
        matching_frames = []
        
        print(f"Matching frames to '{text_prompt}' (chunked processing)...")
        
        # Create progress bar
        pbar = tqdm(total=total_frames) if total_frames else None
        
        try:
            for frame_array, frame_number in frame_generator:
                # Encode frame
                image_embedding = self.encode_frame(frame_array)
                
                # Calculate similarity (cosine similarity - naturally in [0, 1] for normalized vectors)
                similarity = torch.dot(text_embedding, image_embedding).item()
                # CLIP embeddings are normalized, so cosine similarity is already in useful range
                # No need for (similarity + 1) / 2 transformation
                
                all_scores.append((frame_number, similarity))
                
                if pbar:
                    pbar.update(1)
        finally:
            if pbar:
                pbar.close()
        
        # Calculate score statistics
        score_values = [s[1] for s in all_scores]
        score_stats = {
            'min': min(score_values) if score_values else 0,
            'max': max(score_values) if score_values else 0,
            'mean': np.mean(score_values) if score_values else 0,
            'median': np.median(score_values) if score_values else 0,
            'std': np.std(score_values) if score_values else 0,
            'total_frames': len(score_values)
        }
        
        # Determine actual threshold to use
        actual_threshold = threshold
        if use_adaptive and score_values:
            actual_threshold = np.percentile(score_values, adaptive_percentile)
            print(f"\nAdaptive threshold (top {100-adaptive_percentile}%): {actual_threshold:.3f}")
        
        # Filter by threshold
        for frame_number, score in all_scores:
            if score >= actual_threshold:
                matching_frames.append((frame_number, score))
        
        # Sort by confidence score
        matching_frames.sort(key=lambda x: x[1], reverse=True)
        
        # Print statistics
        print(f"\nScore Statistics:")
        print(f"  Total frames analyzed: {score_stats['total_frames']}")
        print(f"  Score range: {score_stats['min']:.3f} - {score_stats['max']:.3f}")
        print(f"  Mean: {score_stats['mean']:.3f} | Median: {score_stats['median']:.3f} | Std: {score_stats['std']:.3f}")
        print(f"  Threshold used: {actual_threshold:.3f}")
        print(f"  Frames above threshold: {len(matching_frames)} ({len(matching_frames)/len(score_values)*100:.1f}%)")
        
        if debug and matching_frames:
            print(f"\nTop 20 matching frames:")
            for i, (frame_num, score) in enumerate(matching_frames[:20]):
                print(f"  {i+1}. Frame {frame_num} - Score: {score:.4f}")
        
        return matching_frames, score_stats
    
    def find_continuous_segments(self, matching_frames, min_length_frames=30):
        """
        Group matching frames into continuous segments.
        
        Args:
            matching_frames: List of (frame_number, score) tuples
            min_length_frames: Minimum segment length in frames
            
        Returns:
            List of (start_frame, end_frame, avg_score) tuples
        """
        if not matching_frames:
            return []
        
        # Extract frame numbers and sort
        frame_numbers = sorted([f[0] for f in matching_frames])
        frame_score_dict = {f[0]: f[1] for f in matching_frames}
        
        segments = []
        segment_start = frame_numbers[0]
        segment_frames = [frame_numbers[0]]
        
        # Use adaptive gap threshold based on sampling rate
        # Allow larger gaps in sparse matching patterns
        max_gap = 15  # Frames can be up to 15 frames apart
        
        for frame_num in frame_numbers[1:]:
            gap = frame_num - segment_frames[-1]
            
            # If gap is small, add to current segment
            if gap <= max_gap:
                segment_frames.append(frame_num)
            else:
                # Check if current segment is long enough
                segment_duration = segment_frames[-1] - segment_frames[0]
                if segment_duration >= min_length_frames or len(segment_frames) >= 5:
                    # Calculate average score
                    scores = [frame_score_dict[fn] for fn in segment_frames]
                    avg_score = sum(scores) / len(scores)
                    segments.append((segment_start, segment_frames[-1], avg_score))
                
                # Start new segment
                segment_start = frame_num
                segment_frames = [frame_num]
        
        # Don't forget the last segment
        segment_duration = segment_frames[-1] - segment_frames[0]
        if segment_duration >= min_length_frames or len(segment_frames) >= 5:
            scores = [frame_score_dict[fn] for fn in segment_frames]
            avg_score = sum(scores) / len(scores)
            segments.append((segment_start, segment_frames[-1], avg_score))
        
        return segments    
    def get_top_k_segments(self, segments, k=5):
        """
        Get only the top K segments by score.
        
        Args:
            segments: List of (start_frame, end_frame, avg_score) tuples
            k: Number of top segments to return
            
        Returns:
            Top K segments sorted by score (best first)
        """
        if k is None or k >= len(segments):
            return segments
        
        # Sort by score and take top K
        sorted_segments = sorted(segments, key=lambda x: x[2], reverse=True)
        return sorted_segments[:k]
    
    def refine_segment_boundaries(self, video_path, segments, threshold, 
                                  search_window=30, video_processor=None, score_stats=None):
        """
        Refine segment boundaries by checking nearby frames using binary search.
        This finds the precise start/end of matching content.
        
        Args:
            video_path: Path to the video file
            segments: List of (start_frame, end_frame, avg_score) tuples
            threshold: CLIP similarity threshold to use (None = use mean score of all frames)
            search_window: How many frames before/after to search
            video_processor: VideoProcessor instance for frame extraction
            score_stats: Dictionary containing statistics of all frame scores (from match_frames_to_text_chunked)
            
        Returns:
            List of refined (start_frame, end_frame, avg_score) tuples
        """
        if not video_processor:
            return segments
        
        # Calculate mean score if threshold is None
        if threshold is None:
            if score_stats and 'mean' in score_stats:
                threshold = score_stats['mean']
                print(f"\nRefinement threshold set to overall mean score: {threshold:.4f}")
            else:
                # Fallback: calculate mean from segments if score_stats not available
                threshold = sum(seg[2] for seg in segments) / len(segments)
                print(f"\nRefinement threshold set to mean score of segments: {threshold:.4f}")
        
        print("\nRefining segment boundaries with nearby frame analysis...")
        refined_segments = []
        
        for start_frame, end_frame, avg_score in tqdm(segments, desc="Refining segments"):
            # Binary search for actual start boundary
            search_start = max(0, start_frame - search_window)
            refined_start = self._binary_search_boundary(
                video_path, video_processor, search_start, start_frame,
                threshold, is_start=True
            )
            
            # Binary search for actual end boundary
            refined_end = self._binary_search_boundary(
                video_path, video_processor, end_frame, end_frame + search_window,
                threshold, is_start=False
            )
            
            # Recalculate average score with refined boundaries
            refined_segments.append((refined_start, refined_end, avg_score))
        
        print(f"Boundary refinement complete.")
        return refined_segments
    
    def _binary_search_boundary(self, video_path, video_processor, low, high, 
                               threshold, is_start=True):
        """
        Binary search to find the exact boundary where frames start/stop matching.
        
        Args:
            video_path: Path to video
            video_processor: VideoProcessor instance
            low: Lower bound frame number
            high: Upper bound frame number
            threshold: CLIP threshold
            is_start: If True, searching for start boundary; if False, for end boundary
            
        Returns:
            Frame number of the boundary
        """
        if low >= high:
            return low
        
        best_boundary = high if is_start else low
        
        while low <= high:
            mid = (low + high) // 2
            
            # Extract and check this frame
            frame = video_processor.extract_single_frame(video_path, mid)
            if frame is None:
                if is_start:
                    low = mid + 1
                else:
                    high = mid - 1
                continue
            
            # Check if frame matches
            image_embedding = self.encode_frame(frame)
            similarity = torch.dot(self.text_embedding_cache, image_embedding).item()
            matches = similarity >= threshold
            
            if is_start:
                # Looking for the earliest matching frame
                if matches:
                    best_boundary = mid
                    high = mid - 1  # Look earlier
                else:
                    low = mid + 1  # Look later
            else:
                # Looking for the latest matching frame
                if matches:
                    best_boundary = mid
                    low = mid + 1  # Look later
                else:
                    high = mid - 1  # Look earlier
        
        return best_boundary
    
    def set_text_embedding_cache(self, text_prompt):
        """
        Cache the text embedding for reuse in boundary refinement.
        
        Args:
            text_prompt: Text to encode and cache
        """
        self.text_embedding_cache = self.encode_text(text_prompt)