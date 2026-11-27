"""
dataset.py
----------
Loads real/fake face images into PyTorch DataLoaders with ImageNet normalization.
Supports both pre-split datasets (140k Kaggle dataset) and single-folder datasets.
"""

import os
import re
import random
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])


class FaceDataset(Dataset):
    def __init__(self, root_dir: str, transform=None):
        """
        PyTorch Dataset for face images organized as:
            root_dir/real/*.jpg
            root_dir/fake/*.jpg
        """
        self.samples = []
        self.transform = transform

        for label, cls in enumerate(["real", "fake"]):
            cls_dir = os.path.join(root_dir, cls)
            if not os.path.isdir(cls_dir):
                continue
            for fname in sorted(os.listdir(cls_dir)):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.samples.append((os.path.join(cls_dir, fname), label))

        if len(self.samples) == 0:
            raise RuntimeError(f"No images found in {root_dir}. Expected <dir>/real and <dir>/fake.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


_FRAME_SUFFIX = re.compile(r"([_\-]?(?:f|frame)?[_\-]?\d+)$", re.IGNORECASE)


def group_id(path: str) -> str:
    cls = os.path.basename(os.path.dirname(path))
    stem = os.path.splitext(os.path.basename(path))[0]
    return f"{cls}/{_FRAME_SUFFIX.sub('', stem) or stem}"


def _split_groups(samples, val_split, test_split, seed, group_split):
    rng = random.Random(seed)
    train, val, test = [], [], []
    for label in (0, 1):
        idx = [i for i, (_, y) in enumerate(samples) if y == label]
        if group_split:
            groups = {}
            for i in idx:
                groups.setdefault(group_id(samples[i][0]), []).append(i)
            units = list(groups.values())
        else:
            units = [[i] for i in idx]
        rng.shuffle(units)

        n = len(idx)
        n_test = max(1, round(n * test_split)) if n >= 3 else 0
        n_val = max(1, round(n * val_split)) if n >= 3 else 0
        bucket_test, bucket_val, bucket_train = [], [], []
        for u in units:
            if len(bucket_test) < n_test:
                bucket_test += u
            elif len(bucket_val) < n_val:
                bucket_val += u
            else:
                bucket_train += u
        train += bucket_train
        val += bucket_val
        test += bucket_test
    return train, val, test


_VAL_NAMES = ("valid", "val", "validation")
_USER_140K = r"D:\deepfake_detector\deepfake_detector\deepfake_detector\dataset\archive\real_vs_fake\real-vs-fake"


def _is_presplit(d):
    def ok(x):
        return os.path.isdir(os.path.join(x, "real")) and os.path.isdir(os.path.join(x, "fake"))
    val = next((n for n in _VAL_NAMES if os.path.isdir(os.path.join(d, n))), None)
    return val if (val and ok(os.path.join(d, "train")) and ok(os.path.join(d, val)) and ok(os.path.join(d, "test"))) else None


def resolve_data_dir(arg, base_dir):
    """--data_dir > $DEEPFAKE_DATA > your 140k path > any train/valid/test folder under <project>/dataset
    > data/processed > dataset."""
    if arg:
        return arg
    env = os.environ.get("DEEPFAKE_DATA")
    if env and os.path.isdir(env):
        return env
    if os.path.isdir(_USER_140K):
        return _USER_140K
    for dirpath, dirnames, _ in os.walk(os.path.join(base_dir, "dataset")):
        if _is_presplit(dirpath):
            return dirpath
    proc = os.path.join(base_dir, "data", "processed")
    return proc if os.path.isdir(proc) else os.path.join(base_dir, "dataset")


def _labels(ds):
    if isinstance(ds, Subset):
        inner = _labels(ds.dataset)
        return [inner[i] for i in ds.indices]
    return [y for _, y in ds.samples]


def get_dataloaders(root_dir: str, batch_size: int = 32, val_split: float = 0.15,
                    test_split: float = 0.15, seed: int = 42, group_split: bool = False,
                    max_samples: int = None):
    """
    Loads pre-split train/valid/test folders (like D:\\...\\real-vs-fake) if present,
    otherwise splits a single root_dir/{real,fake} folder.
    Use max_samples (e.g., 10000) to take a balanced random subset for fast CPU runs.
    """
    num_workers = 0 if os.name == "nt" else 2
    pin = torch.cuda.is_available()
    rng = random.Random(seed)

    def _cap_balanced(ds, limit):
        """Take `limit` images in total, half real and half fake."""
        if limit is None or len(ds) <= limit:
            return ds
        labels = _labels(ds)
        chosen = []
        for cls in (0, 1):
            idx = [i for i, y in enumerate(labels) if y == cls]
            rng.shuffle(idx)
            chosen += idx[: limit // 2]
        rng.shuffle(chosen)
        return Subset(ds, chosen)

    # Case 1: Pre-split dataset (train / valid / test folders)
    val_name = _is_presplit(root_dir)
    if val_name:
        train_set = _cap_balanced(FaceDataset(os.path.join(root_dir, "train"), transform=train_transform), max_samples)
        val_limit = max(2, round(max_samples * 0.2)) if max_samples else None
        val_set = _cap_balanced(FaceDataset(os.path.join(root_dir, val_name), transform=eval_transform), val_limit)
        test_set = _cap_balanced(FaceDataset(os.path.join(root_dir, "test"), transform=eval_transform), val_limit)

        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
        val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
        test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)

        for name, ds in (("train", train_set), ("valid", val_set), ("test", test_set)):
            y = _labels(ds)
            print(f"  {name:<5}: {len(y):>6} images ({len(y) - sum(y)} real / {sum(y)} fake)")
        print("Loaded pre-split dataset (predefined train/valid/test folders)")
        return train_loader, val_loader, test_loader

    # Case 2: Single-folder fallback
    probe = FaceDataset(root_dir, transform=None)
    train_idx, val_idx, test_idx = _split_groups(probe.samples, val_split, test_split, seed, group_split)

    train_set = _cap_balanced(Subset(FaceDataset(root_dir, transform=train_transform), train_idx), max_samples)
    val_limit = max(1, round(max_samples * 0.2)) if max_samples else None
    val_set = _cap_balanced(Subset(FaceDataset(root_dir, transform=eval_transform), val_idx), val_limit)
    test_set = _cap_balanced(Subset(FaceDataset(root_dir, transform=eval_transform), test_idx), val_limit)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)

    print(f"Dataset split -> train: {len(train_set)}, val: {len(val_set)}, test: {len(test_set)}")
    return train_loader, val_loader, test_loader