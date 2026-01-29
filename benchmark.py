"""
Benchmarking script to compare CLIP vs YOLO World performance.

This script measures and compares:
- Model loading time
- Processing speed (frames per second)
- Memory usage
- Matching accuracy
- Output quality
"""

import time
import os
import sys
from pathlib import Path
import argparse
import subprocess
import psutil
import tracemalloc
import numpy as np

# Try to import modules (graceful fallback if not installed)
try:
    import torch
except ImportError:
    torch = None

try:
    import clip
except ImportError:
    clip = None

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


class BenchmarkResults:
    """Store and display benchmark results."""
    
    def __init__(self, name):
        self.name = name
        self.model_load_time = None
        self.first_frame_time = None
        self.avg_frame_time = None
        self.fps = None
        self.memory_used = None
        self.peak_memory = None
        self.total_frames = 0
        self.matching_frames = 0
        self.total_time = None
        
    def display(self):
        print(f"\n{'='*60}")
        print(f"Benchmark Results: {self.name}")
        print(f"{'='*60}")
        if self.model_load_time:
            print(f"Model Loading Time:     {self.model_load_time:.2f}s")
        if self.first_frame_time:
            print(f"First Frame Time:       {self.first_frame_time:.2f}s")
        if self.avg_frame_time:
            print(f"Average Time/Frame:     {self.avg_frame_time:.2f}ms")
        if self.fps:
            print(f"Processing Speed:       {self.fps:.2f} fps")
        if self.total_frames:
            print(f"Total Frames Processed: {self.total_frames}")
        if self.matching_frames:
            print(f"Matching Frames Found:  {self.matching_frames} ({self.matching_frames/self.total_frames*100:.1f}%)")
        if self.peak_memory:
            print(f"Peak Memory Usage:      {self.peak_memory:.2f} MB")
        if self.total_time:
            print(f"Total Processing Time:  {self.total_time:.2f}s")
        print(f"{'='*60}\n")


def benchmark_clip(video_path, text_prompt, sample_rate=15, debug=False):
    """Benchmark CLIP model."""
    if clip is None or torch is None:
        print("CLIP not available. Install with: pip install clip-by-openai torch")
        return None
    
    print(f"\n{'='*60}")
    print("CLIP Benchmark")
    print(f"{'='*60}")
    
    results = BenchmarkResults("CLIP (ViT-L/14)")
    
    # Measure model loading
    print("Loading CLIP model...")
    tracemalloc.start()
    start_time = time.time()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    model, preprocess = clip.load("ViT-L/14", device=device)
    model.eval()
    
    results.model_load_time = time.time() - start_time
    current, peak = tracemalloc.get_traced_memory()
    results.peak_memory = peak / 1024 / 1024
    tracemalloc.stop()
    
    print(f"Model loaded in {results.model_load_time:.2f}s")
    
    # Measure frame processing
    print(f"Processing video with sampling rate {sample_rate}...")
    
    import cv2
    from PIL import Image
    
    cap = cv2.VideoCapture(video_path)
    total_frames_in_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Encode text once
    with torch.no_grad():
        text_tokens = clip.tokenize(text_prompt).to(device)
        text_features = model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)
    
    matching_frames = 0
    frame_times = []
    first_frame = True
    
    frame_count = 0
    processed_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % sample_rate == 0:
            frame_start = time.time()
            
            # Convert and process
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(frame_rgb.astype(np.uint8))
            
            with torch.no_grad():
                image_tensor = preprocess(image).unsqueeze(0).to(device)
                image_features = model.encode_image(image_tensor)
                image_features /= image_features.norm(dim=-1, keepdim=True)
            
            similarity = torch.dot(text_features[0], image_features[0]).item()
            
            if similarity > 0.25:  # Typical threshold
                matching_frames += 1
            
            frame_time = (time.time() - frame_start) * 1000
            frame_times.append(frame_time)
            
            if first_frame:
                results.first_frame_time = time.time() - start_time
                first_frame = False
            
            processed_count += 1
        
        frame_count += 1
    
    cap.release()
    
    results.total_frames = processed_count
    results.matching_frames = matching_frames
    results.avg_frame_time = np.mean(frame_times) if frame_times else 0
    results.fps = 1000 / results.avg_frame_time if results.avg_frame_time > 0 else 0
    results.total_time = sum(frame_times) / 1000 if frame_times else 0
    
    results.display()
    return results


def benchmark_yolo(video_path, text_prompt, sample_rate=15, debug=False):
    """Benchmark YOLO World model."""
    if YOLO is None:
        print("YOLO not available. Install with: pip install ultralytics")
        return None
    
    print(f"\n{'='*60}")
    print("YOLO World Benchmark")
    print(f"{'='*60}")
    
    results = BenchmarkResults("YOLO World (v8x)")
    
    # Measure model loading
    print("Loading YOLO World model...")
    tracemalloc.start()
    start_time = time.time()
    
    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    model = YOLO("yolov8x-worldv2")
    model.to(device)
    
    results.model_load_time = time.time() - start_time
    current, peak = tracemalloc.get_traced_memory()
    results.peak_memory = peak / 1024 / 1024
    tracemalloc.stop()
    
    print(f"Model loaded in {results.model_load_time:.2f}s")
    
    # Measure frame processing
    print(f"Processing video with sampling rate {sample_rate}...")
    
    import cv2
    
    cap = cv2.VideoCapture(video_path)
    total_frames_in_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    classes = [c.strip() for c in text_prompt.replace(';', ',').split(',')]
    classes = [c for c in classes if c]
    
    matching_frames = 0
    frame_times = []
    first_frame = True
    
    frame_count = 0
    processed_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % sample_rate == 0:
            frame_start = time.time()
            
            # Convert to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Run detection
            results_det = model.predict(
                source=frame_rgb,
                classes=classes,
                conf=0.1,
                verbose=False
            )
            
            if results_det and len(results_det) > 0 and results_det[0].boxes is not None:
                if len(results_det[0].boxes) > 0:
                    matching_frames += 1
            
            frame_time = (time.time() - frame_start) * 1000
            frame_times.append(frame_time)
            
            if first_frame:
                results.first_frame_time = time.time() - start_time
                first_frame = False
            
            processed_count += 1
        
        frame_count += 1
    
    cap.release()
    
    results.total_frames = processed_count
    results.matching_frames = matching_frames
    results.avg_frame_time = np.mean(frame_times) if frame_times else 0
    results.fps = 1000 / results.avg_frame_time if results.avg_frame_time > 0 else 0
    results.total_time = sum(frame_times) / 1000 if frame_times else 0
    
    results.display()
    return results


def compare_results(clip_results, yolo_results):
    """Compare and display side-by-side results."""
    if not clip_results or not yolo_results:
        return
    
    print(f"\n{'='*60}")
    print("COMPARISON")
    print(f"{'='*60}")
    
    print(f"\n{'Metric':<25} {'CLIP':<20} {'YOLO':<20} {'Winner':<15}")
    print("-" * 80)
    
    metrics = [
        ("Model Load Time (s)", clip_results.model_load_time, yolo_results.model_load_time, "Lower is better"),
        ("First Frame (s)", clip_results.first_frame_time, yolo_results.first_frame_time, "Lower is better"),
        ("Avg Time/Frame (ms)", clip_results.avg_frame_time, yolo_results.avg_frame_time, "Lower is better"),
        ("Processing Speed (fps)", clip_results.fps, yolo_results.fps, "Higher is better"),
        ("Peak Memory (MB)", clip_results.peak_memory, yolo_results.peak_memory, "Lower is better"),
        ("Total Time (s)", clip_results.total_time, yolo_results.total_time, "Lower is better"),
    ]
    
    for metric_name, clip_val, yolo_val, comparison in metrics:
        if clip_val is not None and yolo_val is not None:
            if "Lower" in comparison:
                winner = "YOLO" if yolo_val < clip_val else "CLIP"
            else:
                winner = "YOLO" if yolo_val > clip_val else "CLIP"
            
            print(f"{metric_name:<25} {clip_val:<20.2f} {yolo_val:<20.2f} {winner:<15}")
    
    print(f"\n{'='*60}")
    print("\nSUMMARY:")
    if yolo_results.avg_frame_time < clip_results.avg_frame_time:
        speedup = clip_results.avg_frame_time / yolo_results.avg_frame_time
        print(f"YOLO is {speedup:.1f}x faster than CLIP")
    else:
        speedup = yolo_results.avg_frame_time / clip_results.avg_frame_time
        print(f"CLIP is {speedup:.1f}x faster than YOLO")
    
    if yolo_results.peak_memory < clip_results.peak_memory:
        savings = clip_results.peak_memory / yolo_results.peak_memory
        print(f"YOLO uses {savings:.1f}x less memory than CLIP")
    else:
        overhead = yolo_results.peak_memory / clip_results.peak_memory
        print(f"CLIP uses {overhead:.1f}x less memory than YOLO")
    
    print(f"\n{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark CLIP vs YOLO World implementations"
    )
    parser.add_argument(
        "-v", "--video",
        help="Video file to benchmark",
        required=True
    )
    parser.add_argument(
        "-p", "--prompt",
        help="Text prompt to search for",
        default="person"
    )
    parser.add_argument(
        "-s", "--sampling",
        help="Sample every Nth frame",
        type=int,
        default=15
    )
    parser.add_argument(
        "--clip-only",
        help="Only benchmark CLIP",
        action="store_true"
    )
    parser.add_argument(
        "--yolo-only",
        help="Only benchmark YOLO",
        action="store_true"
    )
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video):
        print(f"Error: Video file not found: {args.video}")
        sys.exit(1)
    
    print(f"\n{'='*60}")
    print("Video Clipper Performance Benchmark")
    print(f"{'='*60}")
    print(f"Video: {args.video}")
    print(f"Prompt: {args.prompt}")
    print(f"Sampling Rate: Every {args.sampling} frames")
    print(f"{'='*60}")
    
    clip_results = None
    yolo_results = None
    
    if not args.yolo_only:
        clip_results = benchmark_clip(args.video, args.prompt, args.sampling)
    
    if not args.clip_only:
        yolo_results = benchmark_yolo(args.video, args.prompt, args.sampling)
    
    if clip_results and yolo_results:
        compare_results(clip_results, yolo_results)


if __name__ == "__main__":
    main()
