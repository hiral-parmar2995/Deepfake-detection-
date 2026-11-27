"""
scripts/diagnose.py
-------------------
Finds out WHY real images are called fake. It runs one trained model three ways:

  A. on images from the dataset's own test split, preprocessed exactly like training
  B. on the same images through the app's pipeline (face detector + crop, two margins)
  C. optionally on your own photos (--images a.jpg b.jpg ...)

Usage:
  python scripts/diagnose.py --model efficientnet --n 200
  python scripts/diagnose.py --model resnet50 --n 200 --images my_photo.jpg other.jpg
"""

import argparse
import os
import random
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(BASE, "src"))
from dataset import resolve_data_dir, _is_presplit, eval_transform  # noqa: E402
from face_detector import FaceDetector                               # noqa: E402
from model import load_checkpoint                                    # noqa: E402
from video_utils import frame_transform                              # noqa: E402

EXTS = (".jpg", ".jpeg", ".png")


def images_in(folder, n, rng):
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith(EXTS))
    rng.shuffle(files)
    return [os.path.join(folder, f) for f in files[:n]]


@torch.no_grad()
def p_fake(model, tensors, device):
    out = []
    for i in range(0, len(tensors), 32):
        batch = torch.stack(tensors[i:i + 32]).to(device)
        out += F.softmax(model(batch), dim=1)[:, 1].cpu().tolist()
    return np.array(out)


def training_style(path):
    return eval_transform(Image.open(path).convert("RGB"))


def app_style(path, detector, margin):
    img = cv2.imread(path)
    face = detector.detect_and_crop(img, margin=margin) if img is not None else None
    if face is None:
        return None
    return frame_transform(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))


def own_photo_square(path):
    img = cv2.imread(path)
    h, w = img.shape[:2]
    s = min(h, w)
    sq = img[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    sq = cv2.resize(sq, (224, 224), interpolation=cv2.INTER_AREA if s > 224 else cv2.INTER_CUBIC)
    return frame_transform(cv2.cvtColor(sq, cv2.COLOR_BGR2RGB))


def summarize(name, probs, truth):
    """truth: 0 real / 1 fake. Prints how many are called correctly at threshold 0.5."""
    if len(probs) == 0:
        print(f"  {name:<34} no images (face not found)")
        return None
    pred_fake = probs > 0.5
    correct = (~pred_fake).mean() if truth == 0 else pred_fake.mean()
    print(f"  {name:<34} correct {correct * 100:5.1f}%   mean P(fake) {probs.mean():.3f}   n={len(probs)}")
    return correct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="efficientnet", choices=["resnet50", "efficientnet", "xception", "resnet18"])
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--n", type=int, default=200, help="images per class")
    ap.add_argument("--images", nargs="*", default=[], help="your own photos to test")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = os.path.join(BASE, "models", f"deepfake_{args.model}.pt")
    model = load_checkpoint(args.model, ckpt, device)
    data_dir = resolve_data_dir(args.data_dir, BASE)
    test_dir = os.path.join(data_dir, "test") if _is_presplit(data_dir) else data_dir
    print(f"Model: {args.model}   checkpoint: {ckpt}\nTest images from: {test_dir}\n")

    rng = random.Random(0)
    real_paths = images_in(os.path.join(test_dir, "real"), args.n, rng)
    fake_paths = images_in(os.path.join(test_dir, "fake"), args.n, rng)

    print("A. Dataset test images, preprocessed exactly like training")
    a_real = summarize("real images", p_fake(model, [training_style(p) for p in real_paths], device), 0)
    a_fake = summarize("fake images", p_fake(model, [training_style(p) for p in fake_paths], device), 1)

    detector = FaceDetector()
    print(f"\nB. Same images through the app pipeline (face detector: {'YuNet' if detector.yunet else 'Haar'})")
    b_real = {}
    for m in (0.2, 0.5):
        tr = [app_style(p, detector, m) for p in real_paths]
        found = [t for t in tr if t is not None]
        print(f"  margin {m}: face found in {len(found)}/{len(tr)} real images")
        b_real[m] = summarize(f"real, margin {m}", p_fake(model, found, device) if found else np.array([]), 0)
        tf = [t for t in (app_style(p, detector, m) for p in fake_paths) if t is not None]
        summarize(f"fake, margin {m}", p_fake(model, tf, device) if tf else np.array([]), 1)

    if args.images:
        print("\nC. Your own photos (P(fake); > 0.5 means 'Fake')")
        print(f"  {'file':<32} {'whole image':>12} {'detect m=0.2':>13} {'detect m=0.5':>13}")
        for p in args.images:
            row = [p_fake(model, [own_photo_square(p)], device)[0]]
            for m in (0.2, 0.5):
                t = app_style(p, detector, m)
                row.append(p_fake(model, [t], device)[0] if t is not None else float("nan"))
            print(f"  {os.path.basename(p)[:32]:<32} {row[0]:>12.3f} {row[1]:>13.3f} {row[2]:>13.3f}")

    print("\nVERDICT")
    if a_real is not None and a_fake is not None and (a_real < 0.8 or a_fake < 0.8):
        if a_real < 0.2:
            print("  The model calls almost every REAL test image fake: training collapsed to one class.\n"
                  "  Check the training log (val accuracy ~50%?), train longer / use more images, lower lr_stage1.")
        else:
            print("  The model is weak even on its own test split (training problem, not a preprocessing one).\n"
                  "  Train more epochs or more images (--max_samples), and check the training log.")
    elif a_real is not None and any(v is not None for v in b_real.values()) and \
            (a_real - max(v for v in b_real.values() if v is not None)) > 0.15:
        print("  Good on the raw dataset images but worse after the face detector: PREPROCESSING MISMATCH.\n"
              "  In the app: Sidebar > Face preprocessing. Use 'Already a cropped face' for dataset images,\n"
              "  or raise the crop margin (best margin is the one with the higher 'real correct' above).")
    else:
        print("  The model works on the dataset and on detector crops. If YOUR photos are still called fake,\n"
              "  that is DOMAIN SHIFT: this dataset teaches 'FFHQ photo vs StyleGAN image'. Phone photos,\n"
              "  compressed or retouched images fall outside it. Fixes: add your own real photos to\n"
              "  dataset/train/real, add JPEG/resize augmentation, or train on more varied real faces.")


if __name__ == "__main__":
    main()
