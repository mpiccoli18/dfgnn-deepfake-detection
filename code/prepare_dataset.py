import argparse
import os
from pathlib import Path
import cv2
import numpy as np 
from PIL import Image
import torch
from facenet_pytorch import MTCNN

def sampleVideoFrames(videoPath: Path, max_frames: int = 5):
    """
    Sample up to `max_frames` evenly spaced RGB frames from a video file.
    """
    
    cap = cv2.VideoCapture(str(videoPath))
        
    if not cap.isOpened():
        return []
    
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total <= 0:
        cap.release()
        return []
    
    # Pick evenly distributed frame indices across the full video duration
    indices = np.linspace(0, total - 1, num=min(max_frames, total), dtype=int)
    frames = []
    
    for idx in indices:
        # Seek to the target frame and convert BGR (OpenCV) to RGB (PIL)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, bgr = cap.read()
        if ok and bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb))
    
    cap.release()
    
    return frames

def extractFaces(inputDir: Path, outputDir: Path, maxVideos: int = 2000, framesXvideo: int = 5, imgSize: int = 128):
    """
    Detect and save resized face crops from sampled frames of videos in `input_dir`.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mtcnn = MTCNN(image_size=img_size, margin=16, keep_all=False, device=device)
    outputDir.mkdir(parents=True, exist_ok=True)

    # Cap the number of videos processed to keep disk usage and runtime light
    videos = sorted(input_dir.rglob("*.mp4"))[:max_videos]
    saved = 0

    for video in videos:
        
        frames = sample_video_frames(video, max_frames=framesXvideo)
        
        for fileIdx, imgPil in enumerate(frames):
        
            # mtcnn(imgPil) returns a (3, img_size, img_size) tensor or None if no face found
            faceTensor = mtcnn(imgPil)
            
            if faceTensor is None:
                continue
            
            # Convert [-1, 1] or [0, 1] tensor cleanly to uint8 RGB image
            arr = faceTensor.detach().cpu().numpy()
        
            if arr.min() < 0:
                arr = (arr + 1.0) * 127.5
            elif arr.max() <= 1.0:
                arr = arr * 255.0
        
            arr = np.clip(arr, 0, 255).astype(np.uint8)
            arr = np.transpose(arr, (1, 2, 0))  # (H, W, 3)

            out_name = f"{video.stem}_f{fileIdx}.jpg"
            Image.fromarray(arr).save(outputDir / out_name, quality=90)
            saved += 1

    print(f"[{outputDir}] Saved {saved} face crops from {len(videos)} videos.")

if __name__ == "__main__":
    
    fakeVideos = Path("./input/manipulated_sequences/Deepfake/c23/videos")
    realVideos = Path("./input/original_sequences/youtube/c23/videos")
    outputDir = Path("./output")
    maxVideos = 2000
    frames = 5
    imgSize = 128

    # Process real (original) and fake (manipulated) video folders into separate subfolders
    extractFaces(
        realVideos,
        outputDir / "real",
        maxVideos=maxVideos,
        framesXvideo=frames,
        imgSize=imgSize,
    )
    extractFaces(
        fakeVideos,
        outputDir / "fake",
        maxVideos=maxVideos,
        framesXvideo=frames,
        imgSize=imgSize,
    )