"""
evaluate.py
-----------
Evaluates trained models (ResNet-50, EfficientNet, Xception, or All) on the test split.
Generates:
  - outputs/classification_report_{model}.txt
  - outputs/confusion_matrix_{model}.png
  - outputs/roc_curve_{model}.png
  - outputs/models_comparison_barchart.png (when evaluating all models)
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    accuracy_score,
    precision_recall_fscore_support
)
import torch
import torch.nn.functional as F
from tqdm import tqdm

from dataset import get_dataloaders, resolve_data_dir
from model import load_checkpoint


def plot_confusion_matrix(y_true, y_pred, classes, output_path, model_name):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    cax = ax.matshow(cm, cmap=plt.cm.Blues)
    fig.colorbar(cax)

    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix: {model_name.upper()}", pad=20)

    for i in range(len(classes)):
        for j in range(len(classes)):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=14)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_roc_curve(y_true, y_scores, output_path, model_name):
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve: {model_name.upper()}")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_comparison_chart(results, output_path):
    models = [r["name"].upper() for r in results]
    accs = [r["accuracy"] * 100 for r in results]
    f1s = [r["f1"] * 100 for r in results]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    rects1 = ax.bar(x - width/2, accs, width, label='Accuracy (%)', color='#2b5c8f')
    rects2 = ax.bar(x + width/2, f1s, width, label='F1-Score (%)', color='#d95f02')

    ax.set_ylabel('Scores (%)')
    ax.set_title('Deepfake Detection Architecture Comparison: ResNet50 vs EfficientNet vs Xception')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim([0, 110])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    for rects in [rects1, rects2]:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.1f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Comparison chart saved to {output_path}")


def evaluate_single(model_name, test_loader, device, base_dir, output_dir):
    model_path = os.path.join(base_dir, "models", f"deepfake_{model_name}.pt")
    if not os.path.exists(model_path):
        # Fallback check
        if model_name == "resnet50" and os.path.exists(os.path.join(base_dir, "models", "deepfake_resnet18.pt")):
            model_path = os.path.join(base_dir, "models", "deepfake_resnet18.pt")
            model_name = "resnet18"
        else:
            print(f"Skipping {model_name}: checkpoint not found at {model_path}")
            return None

    print(f"\nEvaluating: {model_name.upper()} ({model_path})")
    model = load_checkpoint(model_name, model_path, device)

    y_true, y_pred, y_scores = [], [], []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc=f"Testing {model_name}"):
            images = images.to(device)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)

            fake_probs = probs[:, 1].cpu().numpy()
            preds = probs.argmax(dim=1).cpu().numpy()

            y_scores.extend(fake_probs)
            y_pred.extend(preds)
            y_true.extend(labels.numpy())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_scores = np.array(y_scores)

    n_real, n_fake = int((y_true == 0).sum()), int((y_true == 1).sum())
    caveat = ""
    if min(n_real, n_fake) < 25:
        caveat = (f"WARNING: test set has {n_real} real / {n_fake} fake images. "
                  "Too small for these metrics to be meaningful.\n")
        print(caveat.strip())

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    report = classification_report(y_true, y_pred, target_names=["Real", "Fake"], zero_division=0)

    print(f"[{model_name.upper()}] Acc: {acc*100:.2f}% | Prec: {prec*100:.2f}% | Rec: {rec*100:.2f}% | F1: {f1*100:.2f}%")

    # Save reports
    report_file = os.path.join(output_dir, f"classification_report_{model_name}.txt")
    with open(report_file, "w") as f:
        f.write(f"Deepfake Detector Evaluation Report: {model_name.upper()}\n")
        f.write("=" * 50 + "\n")
        f.write(f"Test images: {n_real} real / {n_fake} fake\n")
        f.write(caveat)
        f.write(f"Accuracy:  {acc * 100:.2f}%\n")
        f.write(f"Precision: {prec * 100:.2f}%\n")
        f.write(f"Recall:    {rec * 100:.2f}%\n")
        f.write(f"F1-Score:  {f1 * 100:.2f}%\n\n")
        f.write(report)

    plot_confusion_matrix(y_true, y_pred, ["Real", "Fake"],
                          os.path.join(output_dir, f"confusion_matrix_{model_name}.png"), model_name)
    if n_real and n_fake:  # ROC is undefined with a single class
        plot_roc_curve(y_true, y_scores,
                       os.path.join(output_dir, f"roc_curve_{model_name}.png"), model_name)

    return {"name": model_name, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
            "n_real": n_real, "n_fake": n_fake}


def main():
    parser = argparse.ArgumentParser(description="Evaluate Deepfake Detectors")
    parser.add_argument("--model", type=str, default="all",
                        choices=["resnet50", "efficientnet", "xception", "resnet18", "all"])
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--group_split", action="store_true",
                        help="Must match the flag used for training so the test split is identical")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Optional cap on samples for faster CPU evaluation (e.g., 10000 -> 2000 test images)")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(base_dir, "outputs")
    os.makedirs(output_dir, exist_ok=True)

    data_dir = resolve_data_dir(args.data_dir, base_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on device: {device} | Dataset: {data_dir}")

    _, _, test_loader = get_dataloaders(
        data_dir,
        batch_size=args.batch_size,
        group_split=args.group_split,
        max_samples=args.max_samples
    )

    models_to_eval = ["resnet50", "efficientnet", "xception"] if args.model == "all" else [args.model]
    results = []

    for m in models_to_eval:
        res = evaluate_single(m, test_loader, device, base_dir, output_dir)
        if res:
            results.append(res)

    if len(results) > 1:
        plot_comparison_chart(results, os.path.join(output_dir, "models_comparison_barchart.png"))
        print("\n" + "=" * 65)
        print("COMPARATIVE EVALUATION SUMMARY")
        print("=" * 65)
        print(f"{'Model':<16} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
        print("-" * 65)
        for r in results:
            print(f"{r['name'].upper():<16} | {r['accuracy']*100:>8.2f}% | {r['precision']*100:>8.2f}% | {r['recall']*100:>8.2f}% | {r['f1']*100:>8.2f}%")
        print("=" * 65)


if __name__ == "__main__":
    main()

