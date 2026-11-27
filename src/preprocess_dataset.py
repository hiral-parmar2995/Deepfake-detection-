"""
preprocess_dataset.py
---------------------
Preprocesses raw images by detecting faces, cropping them, and saving
them into standard 224x224 RGB image format for model training.
"""

import os
import sys
import argparse
import cv2
from tqdm import tqdm

from face_detector import FaceDetector


def preprocess_folder(input_dir: str, output_dir: str, detector: FaceDetector, keep_fallback: bool = False):
    os.makedirs(output_dir, exist_ok=True)
    valid_exts = (".jpg", ".jpeg", ".png")
    filenames = [f for f in os.listdir(input_dir) if f.lower().endswith(valid_exts)]

    print(f"Processing {len(filenames)} images from: {input_dir}")
    saved_count = 0
    fallback_count = 0

    for fname in tqdm(filenames, desc=os.path.basename(input_dir)):
        src_path = os.path.join(input_dir, fname)
        img = cv2.imread(src_path)
        if img is None:
            continue

        face = detector.detect_and_crop(img, output_size=(224, 224))
        if face is None:
            fallback_count += 1
            if not keep_fallback:
                # Dropped on purpose: if one class fails detection more often, center-crops
                # would let the model learn "framing" instead of manipulation artifacts.
                print(f"  skipped (no face): {fname}")
                continue
            h, w = img.shape[:2]
            min_dim = min(h, w)
            sy = (h - min_dim) // 2
            sx = (w - min_dim) // 2
            face = cv2.resize(img[sy:sy + min_dim, sx:sx + min_dim], (224, 224))
        else:
            saved_count += 1

        dst_path = os.path.join(output_dir, fname)
        cv2.imwrite(dst_path, face)

    print(f"Done: {saved_count} face-crops saved, {fallback_count} images without a detected face "
          f"({'center-cropped' if keep_fallback else 'skipped'}).")


def main():
    parser = argparse.ArgumentParser(description="Preprocess face dataset.")
    parser.add_argument("--raw_dir", type=str, default=None, help="Directory containing raw/real and raw/fake")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory for processed faces")
    parser.add_argument("--keep_fallback", action="store_true",
                        help="Center-crop images where no face is found instead of skipping them")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Detect raw directory
    if args.raw_dir:
        raw_dir = args.raw_dir
    elif os.path.isdir(os.path.join(base_dir, "data", "raw")):
        raw_dir = os.path.join(base_dir, "data", "raw")
    elif os.path.isdir(os.path.join(base_dir, "dataset")):
        raw_dir = os.path.join(base_dir, "dataset")
    else:
        raw_dir = os.path.join(base_dir, "data", "raw")

    # Detect output directory
    if args.out_dir:
        out_dir = args.out_dir
    elif raw_dir.endswith("raw"):
        out_dir = os.path.join(os.path.dirname(raw_dir), "processed")
    else:
        out_dir = os.path.join(base_dir, "data", "processed")

    print(f"Raw directory:       {raw_dir}")
    print(f"Processed directory: {out_dir}")

    detector = FaceDetector(margin=0.2)

    for category in ["real", "fake"]:
        src_cat = os.path.join(raw_dir, category)
        dst_cat = os.path.join(out_dir, category)
        if os.path.isdir(src_cat):
            preprocess_folder(src_cat, dst_cat, detector, args.keep_fallback)
        else:
            print(f"Warning: Directory not found: {src_cat}")


if __name__ == "__main__":
    main()
