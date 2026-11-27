"""
video_utils.py
--------------
Video = sampled frames -> face crop -> the SAME image classifier -> aggregate.
No separate video model is trained.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

from face_detector import FaceDetector

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

frame_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

THUMB_MAX_W = 480


def _thumb(frame):
    h, w = frame.shape[:2]
    if w <= THUMB_MAX_W:
        return frame
    return cv2.resize(frame, (THUMB_MAX_W, int(h * THUMB_MAX_W / w)))


def extract_frames(video_path: str, frame_interval_sec: float = 1.0, max_frames: int = 32):
    """
    Sample frames at a regular interval (at most `max_frames`, spread evenly).
    Skipped frames are only grab()-ed, not decoded, which is much faster.

    Returns: list of (timestamp_sec, BGR frame).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(fps * frame_interval_sec)))

    wanted = None
    if total > 0:
        idxs = list(range(0, total, step))
        if len(idxs) > max_frames:
            idxs = [idxs[i] for i in np.linspace(0, len(idxs) - 1, max_frames).astype(int)]
        wanted = set(idxs)

    frames, idx = [], 0
    while True:
        if not cap.grab():
            break
        take = (idx in wanted) if wanted is not None else (idx % step == 0)
        if take:
            ok, frame = cap.retrieve()
            if ok:
                frames.append((idx / fps, frame))
                if len(frames) >= max_frames:
                    break
        idx += 1

    cap.release()
    return frames


def predict_video(video_path: str, model, device, detector=None,
                  frame_interval_sec: float = 1.0, aggregation: str = "average",
                  max_frames: int = 32, threshold: float = 0.5, progress_cb=None):
    """
    Returns a dict with: final_label, confidence, mean_fake_probability,
    num_frames_sampled, num_frames_analyzed, per_frame_probabilities, frame_results.
    frame_results items: {frame, face, time_sec, fake_probability}.
    """
    if detector is None:
        detector = FaceDetector()

    frames = extract_frames(video_path, frame_interval_sec, max_frames)
    if not frames:
        return {"error": "Could not read any frames from this video."}

    frame_results = []
    model.eval()
    with torch.no_grad():
        for i, (t, frame) in enumerate(frames):
            if progress_cb:
                progress_cb((i + 1) / len(frames))
            face = detector.detect_and_crop(frame)
            if face is None:
                continue
            face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            tensor = frame_transform(face_rgb).unsqueeze(0).to(device)
            fake_prob = F.softmax(model(tensor), dim=1)[0, 1].item()
            frame_results.append({
                "frame": _thumb(frame), "face": face, "time_sec": float(t),
                "fake_probability": fake_prob,
            })

    if not frame_results:
        return {"error": "No faces detected in any sampled frame."}

    probs = np.array([r["fake_probability"] for r in frame_results])
    frac_fake = float((probs > threshold).mean())

    if aggregation == "majority":
        final_label = "Fake" if frac_fake > 0.5 else "Real"
        confidence = frac_fake if final_label == "Fake" else 1.0 - frac_fake
    else:
        avg = float(probs.mean())
        final_label = "Fake" if avg > threshold else "Real"
        confidence = avg if final_label == "Fake" else 1.0 - avg

    return {
        "final_label": final_label,
        "confidence": float(confidence),
        "mean_fake_probability": float(probs.mean()),
        "fraction_frames_fake": frac_fake,
        "num_frames_sampled": len(frames),
        "num_frames_analyzed": len(frame_results),
        "per_frame_probabilities": probs.tolist(),
        "frame_results": frame_results,
    }
