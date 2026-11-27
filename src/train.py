"""
train.py
--------
Unified Training Pipeline supporting:
  1. ResNet-50 (--model resnet50)
  2. EfficientNet-B0 (--model efficientnet)
  3. Xception Net (--model xception)
  4. Train All Three & Benchmark (--model all)

Saves checkpoints to:
  models/deepfake_resnet50.pt
  models/deepfake_efficientnet.pt
  models/deepfake_xception.pt
"""

import os
import time
import argparse
import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm

from dataset import get_dataloaders, resolve_data_dir
from model import build_model, unfreeze_last_block, set_frozen_bn_eval


def train_one_epoch(model, loader, criterion, optimizer, device, keep_frozen_bn_eval=True):
    model.train()
    if keep_frozen_bn_eval:
        set_frozen_bn_eval(model)  # frozen BN layers must not update running stats
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Training", leave=False):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)

    epoch_loss = total_loss / max(1, total)
    epoch_acc = correct / max(1, total)
    return epoch_loss, epoch_acc


def evaluate_model(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating", leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)

    val_loss = total_loss / max(1, total)
    val_acc = correct / max(1, total)
    return val_loss, val_acc


def train_single_model(model_name: str, train_loader, val_loader, device, save_path,
                       epochs_stage1=3, epochs_stage2=3, lr_stage1=1e-3, lr_stage2=1e-4):
    print("\n" + "=" * 60)
    print(f"TRAINING MODEL: {model_name.upper()}")
    print("=" * 60)

    criterion = nn.CrossEntropyLoss()
    best_val_acc = 0.0
    t0 = time.time()

    # Model initialization
    freeze = False if model_name.lower() == "xception" else True
    model = build_model(model_name=model_name, freeze_backbone=freeze).to(device)

    # Stage 1: Feature head training (or direct training for Xception)
    print(f"--- Stage 1: Initial Warmup ({epochs_stage1} epochs) ---")
    optimizer = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr_stage1)

    for epoch in range(1, epochs_stage1 + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        v_loss, v_acc = evaluate_model(model, val_loader, criterion, device)
        print(f"Epoch {epoch:02d}/{epochs_stage1:02d} | Train Acc: {tr_acc*100:.2f}% (loss: {tr_loss:.4f}) | Val Acc: {v_acc*100:.2f}% (loss: {v_loss:.4f})")

        if v_acc >= best_val_acc:
            best_val_acc = v_acc
            torch.save(model.state_dict(), save_path)
            print(f" -> Saved best checkpoint ({best_val_acc*100:.2f}%) to {save_path}")

    # Stage 2: Fine-Tuning
    if epochs_stage2 > 0:
        print(f"\n--- Stage 2: Fine-Tuning Top Layers ({epochs_stage2} epochs) ---")
        model = unfreeze_last_block(model)
        optimizer = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr_stage2)

        for epoch in range(1, epochs_stage2 + 1):
            tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            v_loss, v_acc = evaluate_model(model, val_loader, criterion, device)
            print(f"Epoch {epoch:02d}/{epochs_stage2:02d} | Train Acc: {tr_acc*100:.2f}% (loss: {tr_loss:.4f}) | Val Acc: {v_acc*100:.2f}% (loss: {v_loss:.4f})")

            if v_acc >= best_val_acc:
                best_val_acc = v_acc
                torch.save(model.state_dict(), save_path)
                print(f" -> Saved best checkpoint ({best_val_acc*100:.2f}%) to {save_path}")

    train_time = time.time() - t0
    print(f"Finished {model_name}. Best Val Acc: {best_val_acc*100:.2f}% in {train_time:.1f}s.")
    return {"model": model_name, "best_val_acc": best_val_acc, "train_time": train_time, "save_path": save_path}


def main():
    parser = argparse.ArgumentParser(description="Train Deepfake Detector Models")
    parser.add_argument("--model", type=str, default="resnet50",
                        choices=["resnet50", "efficientnet", "xception", "resnet18", "all"],
                        help="Model architecture to train")
    parser.add_argument("--data_dir", type=str, default=None, help="Processed dataset directory")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs_stage1", type=int, default=3)
    parser.add_argument("--epochs_stage2", type=int, default=3)
    parser.add_argument("--lr_stage1", type=float, default=1e-3)
    parser.add_argument("--lr_stage2", type=float, default=1e-4)
    parser.add_argument("--group_split", action="store_true",
                        help="Keep frames of the same video/identity in one split (only for single-folder datasets)")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Cap training images (half real, half fake) for fast CPU runs, e.g. 10000")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    data_dir = resolve_data_dir(args.data_dir, base_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Dataset: {data_dir}")

    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir,
        batch_size=args.batch_size,
        group_split=args.group_split,
        max_samples=args.max_samples
    )

    models_to_train = ["resnet50", "efficientnet", "xception"] if args.model == "all" else [args.model]
    results = []

    for m_name in models_to_train:
        save_file = os.path.join(models_dir, f"deepfake_{m_name}.pt")
        res = train_single_model(
            model_name=m_name,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            save_path=save_file,
            epochs_stage1=args.epochs_stage1,
            epochs_stage2=args.epochs_stage2,
            lr_stage1=args.lr_stage1,
            lr_stage2=args.lr_stage2
        )
        results.append(res)

    if len(results) > 1:
        print("\n" + "=" * 60)
        print("THREE-MODEL BENCHMARK COMPARISON SUMMARY")
        print("=" * 60)
        print(f"{'Model':<16} | {'Best Val Accuracy':<18} | {'Training Time (s)':<18}")
        print("-" * 60)
        for r in results:
            print(f"{r['model'].upper():<16} | {r['best_val_acc']*100:>16.2f}% | {r['train_time']:>16.1f}s")
        print("=" * 60)


if __name__ == "__main__":
    main()
