"""
scripts/prepare_samples.py
--------------------------
Generates initial sample dataset, test images, test video,
and trains a lightweight baseline checkpoint so the entire application
is fully testable out-of-the-box.
"""

import os
import sys
import shutil
import subprocess
import cv2
import numpy as np
import torch

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from face_detector import FaceDetector
from model import build_model, unfreeze_last_block
from train import train_one_epoch, evaluate_model as evaluate
from dataset import get_dataloaders


def create_face_variations(base_face, count=25):
    """Generate subtle variations of a face representing real samples."""
    variations = []
    h, w = base_face.shape[:2]

    for i in range(count):
        img = base_face.copy()
        # Random brightness / contrast
        alpha = np.random.uniform(0.85, 1.15)
        beta = np.random.uniform(-15, 15)
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

        # Random horizontal flip
        if np.random.rand() > 0.5:
            img = cv2.flip(img, 1)

        # Small rotation
        angle = np.random.uniform(-7, 7)
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

        variations.append(img)
    return variations


def create_fake_variations(base_face, count=25):
    """Generate synthetic deepfake artifacts (blending seams, warping, frequency distortion)."""
    variations = []
    h, w = base_face.shape[:2]

    for i in range(count):
        img = base_face.copy()

        # Artifact 1: Blended inner face region (boundary artifact typical of DeepFake/FaceSwap)
        center_x, center_y = w // 2, int(h * 0.55)
        radius_x, radius_y = int(w * 0.28), int(h * 0.32)

        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(mask, (center_x, center_y), (radius_x, radius_y), 0, 0, 360, 255, -1)
        mask_blur = cv2.GaussianBlur(mask, (21, 21), 11) / 255.0
        mask_blur = np.repeat(mask_blur[:, :, np.newaxis], 3, axis=2)

        # Warped/filtered inner face
        inner = cv2.GaussianBlur(img, (9, 9), 3.0)
        inner = cv2.convertScaleAbs(inner, alpha=1.2, beta=-10)

        # Artifact 2: Color tone mismatch
        inner[:, :, 0] = np.clip(inner[:, :, 0] * 1.15, 0, 255)  # slight hue shift

        blended = (1.0 - mask_blur) * img.astype(np.float32) + mask_blur * inner.astype(np.float32)
        blended = np.clip(blended, 0, 255).astype(np.uint8)

        # Artifact 3: subtle JPEG compression blockiness
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), int(np.random.uniform(40, 65))]
        _, enc = cv2.imencode('.jpg', blended, encode_param)
        artifact_img = cv2.imdecode(enc, cv2.IMREAD_COLOR)

        variations.append(artifact_img)
    return variations


def generate_sample_video(output_path, face_frames, fps=10, duration_sec=3):
    """Generates an MP4 video clip for testing video deepfake detection."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    h, w = 320, 320
    # H.264 ('avc1') plays in browsers/Streamlit; fall back to mp4v if OpenCV lacks it.
    out = None
    for code in ('avc1', 'H264', 'mp4v'):
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*code), fps, (w, h))
        if out.isOpened():
            break
    if code == 'mp4v':
        print('NOTE: H.264 unavailable; re-encode with: ffmpeg -i in.mp4 -c:v libx264 -pix_fmt yuv420p out.mp4')

    total_frames = fps * duration_sec
    for i in range(total_frames):
        base = face_frames[i % len(face_frames)]
        # Embed face inside a 320x320 canvas
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[:] = (30, 30, 30)

        fh, fw = base.shape[:2]
        resized = cv2.resize(base, (224, 224))
        # Add slight floating motion
        dx = int(10 * np.sin(i / 3.0))
        dy = int(8 * np.cos(i / 3.0))
        y1 = max(0, 48 + dy)
        x1 = max(0, 48 + dx)
        canvas[y1:y1 + 224, x1:x1 + 224] = resized[:min(224, h - y1), :min(224, w - x1)]

        out.write(canvas)

    out.release()
    if code == 'mp4v' and shutil.which('ffmpeg'):  # make it browser-playable
        tmp = output_path + '.h264.mp4'
        rc = subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', output_path, '-c:v', 'libx264',
                             '-pix_fmt', 'yuv420p', tmp]).returncode
        if rc == 0:
            os.replace(tmp, output_path)
    print(f"Sample video created: {output_path}")


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    test_img_path = os.path.join(base_dir, "test_images", "sample_face.jpg")

    if not os.path.exists(test_img_path):
        print(f"Error: {test_img_path} not found.")
        return

    base_bgr = cv2.imread(test_img_path)
    detector = FaceDetector()
    face = detector.detect_and_crop(base_bgr, output_size=(224, 224))
    if face is None:
        face = cv2.resize(base_bgr, (224, 224))

    # 1. Populate dataset/real and dataset/fake
    real_dir = os.path.join(base_dir, "dataset", "real")
    fake_dir = os.path.join(base_dir, "dataset", "fake")
    os.makedirs(real_dir, exist_ok=True)
    os.makedirs(fake_dir, exist_ok=True)

    print("Generating dataset samples...")
    real_faces = create_face_variations(face, count=30)
    fake_faces = create_fake_variations(face, count=30)

    for idx, f in enumerate(real_faces):
        cv2.imwrite(os.path.join(real_dir, f"real_{idx:03d}.jpg"), f)
    for idx, f in enumerate(fake_faces):
        cv2.imwrite(os.path.join(fake_dir, f"fake_{idx:03d}.jpg"), f)

    print(f"Generated {len(real_faces)} real samples and {len(fake_faces)} fake samples.")

    # 2. Save sample images in test_images
    test_dir = os.path.join(base_dir, "test_images")
    cv2.imwrite(os.path.join(test_dir, "test_real.jpg"), real_faces[0])
    cv2.imwrite(os.path.join(test_dir, "test_fake.jpg"), fake_faces[0])

    # 3. Create test videos
    video_dir = os.path.join(base_dir, "test_videos")
    generate_sample_video(os.path.join(video_dir, "sample_real.mp4"), real_faces)
    generate_sample_video(os.path.join(video_dir, "sample_fake.mp4"), fake_faces)

    # 4. Train a baseline checkpoint
    print("\nTraining smoke-test model on SYNTHETIC sample data (blur/tint 'fakes'; accuracy is NOT meaningful)...")
    device = torch.device("cpu")
    model_save_path = os.path.join(base_dir, "models", "smoke_test_resnet50.pt")  # never overwrite a real checkpoint
    data_dir = os.path.join(base_dir, "dataset")

    train_loader, val_loader, test_loader = get_dataloaders(data_dir, batch_size=8)
    model = build_model("resnet50", freeze_backbone=True).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)

    for epoch in range(1, 4):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(f"Epoch {epoch:02d} | Train Acc: {train_acc*100:.1f}% | Val Acc: {val_acc*100:.1f}%")

    model = unfreeze_last_block(model)
    torch.save(model.state_dict(), model_save_path)
    print(f"Baseline model successfully saved to: {model_save_path}")


if __name__ == "__main__":
    main()
