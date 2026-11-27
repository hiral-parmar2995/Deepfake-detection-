"""
predict.py
----------
Standalone inference CLI tool for Deepfake Detection on images or videos.
Supports ResNet-50, EfficientNet, and Xception models.

Usage:
  python src/predict.py --input test_images/test_fake.jpg --model_name resnet50 --save_gradcam
  python src/predict.py --input test_images/test_fake.jpg --model_name efficientnet
  python src/predict.py --input test_images/test_fake.jpg --model_name xception
  python src/predict.py --input test_videos/sample_fake.mp4 --model_name resnet50
"""

import os
import sys
import argparse
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from face_detector import FaceDetector
from model import load_checkpoint
from video_utils import predict_video, frame_transform
from gradcam_utils import generate_gradcam


def predict_single_image(image_path: str, model, detector, device, model_name="resnet50", output_dir=None):
    if not os.path.exists(image_path):
        print(f"Error: File not found at {image_path}")
        return

    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        print(f"Error: Could not read image at {image_path}")
        return

    face = detector.detect_and_crop(image_bgr)
    if face is None:
        print("Result: No face detected in image.")
        return

    face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    tensor = frame_transform(face_rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)
        fake_prob = F.softmax(output, dim=1)[0, 1].item()

    label = "Fake" if fake_prob > 0.5 else "Real"
    confidence = fake_prob if label == "Fake" else 1.0 - fake_prob

    print("\n" + "=" * 45)
    print(f"Model:      {model_name.upper()}")
    print(f"File:       {image_path}")
    print(f"Verdict:    {label.upper()}")
    print(f"Confidence: {confidence * 100:.2f}%")
    print(f"Fake Prob:  {fake_prob:.4f}")
    print("=" * 45)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        heatmap, _, explained = generate_gradcam(model, face_rgb, tensor, device)  # explains the predicted class
        heatmap_bgr = cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR)
        save_path = os.path.join(output_dir, f"gradcam_{model_name}_{os.path.basename(image_path)}")
        cv2.imwrite(save_path, heatmap_bgr)
        print(f"Grad-CAM ({'Fake' if explained == 1 else 'Real'} evidence) saved to: {save_path}")


def predict_single_video(video_path: str, model, detector, device, model_name="resnet50"):
    if not os.path.exists(video_path):
        print(f"Error: File not found at {video_path}")
        return

    print(f"Analyzing video with {model_name.upper()}: {video_path} ...")
    result = predict_video(video_path, model, device, detector, frame_interval_sec=1.0)

    if "error" in result:
        print(f"Result: {result['error']}")
        return

    print("\n" + "=" * 45)
    print(f"Model:              {model_name.upper()}")
    print(f"Video:              {video_path}")
    print(f"Final Verdict:      {result['final_label'].upper()}")
    print(f"Confidence:         {result['confidence'] * 100:.2f}%")
    print(f"Frames Analyzed:    {result['num_frames_analyzed']}")
    print("Per-frame fake probabilities:")
    for idx, prob in enumerate(result['per_frame_probabilities']):
        status = "FAKE" if prob > 0.5 else "REAL"
        print(f"  Frame {idx+1:02d}: {prob:.4f} ({status})")
    print("=" * 45)


def main():
    parser = argparse.ArgumentParser(description="Deepfake Detection Inference")
    parser.add_argument("--input", type=str, required=True, help="Path to input image or video")
    parser.add_argument("--model_name", type=str, default="resnet50",
                        choices=["resnet50", "efficientnet", "xception", "resnet18"],
                        help="Architecture to use for inference")
    parser.add_argument("--model_path", type=str, default=None, help="Custom checkpoint path")
    parser.add_argument("--save_gradcam", action="store_true", help="Save Grad-CAM visualization for images")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Locate model checkpoint
    if args.model_path:
        checkpoint_path = args.model_path
    else:
        checkpoint_path = os.path.join(base_dir, "models", f"deepfake_{args.model_name}.pt")
        # Check backward compatibility fallback
        if not os.path.exists(checkpoint_path) and args.model_name == "resnet50":
            alt_path = os.path.join(base_dir, "models", "deepfake_resnet18.pt")
            if os.path.exists(alt_path):
                checkpoint_path = alt_path
                args.model_name = "resnet18"

    if not os.path.exists(checkpoint_path):
        print(f"Error: Model not found at {checkpoint_path}.")
        print(f"Please train the model first: python src/train.py --model {args.model_name}")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.model_name.upper()} from {checkpoint_path} onto {device}...")

    model = load_checkpoint(args.model_name, checkpoint_path, device)

    detector = FaceDetector(margin=0.2)

    image_exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    video_exts = (".mp4", ".avi", ".mov", ".mkv", ".webm")
    ext = os.path.splitext(args.input)[1].lower()

    if ext in image_exts:
        out_dir = os.path.join(base_dir, "outputs") if args.save_gradcam else None
        predict_single_image(args.input, model, detector, device, model_name=args.model_name, output_dir=out_dir)
    elif ext in video_exts:
        predict_single_video(args.input, model, detector, device, model_name=args.model_name)
    else:
        print(f"Unsupported file format: {ext}")


if __name__ == "__main__":
    main()
