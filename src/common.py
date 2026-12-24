"""Shared plumbing for the HW4 scripts.

This is the starter notebook's setup code (course/hw_starter.ipynb: setup, data, model utilities,
compute logging, checkpoints, linear probe) moved into a module, so that long runs can go
as plain scripts. Differences from the notebook:

* device: CUDA if present, else Apple MPS, else CPU (the notebook only knew CUDA/CPU).
* the image cache is opened with np.load(mmap_mode="r") inside each DataLoader worker,
  so worker processes share one copy of the 2.3 GB cache through the OS page cache.

retrieval_eval.py is imported as is and never modified.
"""
import csv
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import v2

from retrieval_eval import (collapse_stats, download_cub, load_cub_images, load_cub_index,  # noqa: F401
                            make_splits, retrieval_metrics, save_result)

HW_DIR = Path(__file__).resolve().parent.parent   # the project folder, one level above src/
DATA_ROOT = Path(os.environ.get("DATA_ROOT", HW_DIR / "data"))
RESULTS_PATH = HW_DIR / "results.json"
COMPUTE_LOG_PATH = HW_DIR / "compute_log.csv"
CKPT_DIR = HW_DIR / "checkpoints"
LOG_DIR = HW_DIR / "logs"
CACHE_SIZE, CROP = 256, 224
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

if torch.cuda.is_available():
    device = torch.device("cuda")
    DEVICE_NAME = torch.cuda.get_device_name(0)
elif torch.backends.mps.is_available():
    device = torch.device("mps")
    DEVICE_NAME = "Apple M4 Pro (mps)"
else:
    device = torch.device("cpu")
    DEVICE_NAME = "cpu"


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)   # also seeds the MPS and CUDA generators


def sync():
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
CUB_DIR = DATA_ROOT / "CUB_200_2011"


def cache_path():
    return CUB_DIR / f"cache_{CACHE_SIZE}_11788.npy"   # file name used by load_cub_images


def load_index_and_splits(label_fraction=1.0, split_seed=0):
    cub = load_cub_index(CUB_DIR)
    splits = make_splits(cub["labels"], cub["official_train"], label_fraction=label_fraction, seed=split_seed)
    return cub, splits


class CachedImages(Dataset):
    """(image, label) pairs from the uint8 cache, as in the starter. The cache is memory-mapped lazily,
    so the dataset can be sent to worker processes without copying 2.3 GB."""

    def __init__(self, indices, labels_all, transform=None):
        self.indices = np.asarray(indices)
        self.labels_all = np.asarray(labels_all)
        self.transform = transform
        self._images = None

    def images(self):
        if self._images is None:
            self._images = np.load(cache_path(), mmap_mode="r")
        return self._images

    def __getstate__(self):   # never pickle the memory map
        state = self.__dict__.copy()
        state["_images"] = None
        return state

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        x = torch.from_numpy(np.array(self.images()[j])).permute(2, 0, 1)   # uint8 (3, H, W)
        if self.transform is not None:
            x = self.transform(x)
        return x, int(self.labels_all[j])


class TwoViewDataset(Dataset):
    """Two augmented views of the same cached image and no label (SSL code cannot see labels)."""

    def __init__(self, indices, labels_all, transform):
        self.base = CachedImages(indices, labels_all, None)
        self.transform = transform

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, _ = self.base[i]
        return self.transform(x), self.transform(x)


train_tf = v2.Compose([
    v2.RandomResizedCrop(CROP, antialias=True),
    v2.RandomHorizontalFlip(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
eval_tf = v2.Compose([
    v2.CenterCrop(CROP),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def ssl_aug(name="default"):
    """SSL augmentations. 'default' is the starter's default_ssl_aug."""
    if name == "default":
        return v2.Compose([
            v2.RandomResizedCrop(CROP, scale=(0.2, 1.0), antialias=True),
            v2.RandomHorizontalFlip(),
            v2.RandomApply([v2.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
            v2.RandomGrayscale(p=0.2),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    if name == "crop_flip":   # no color changes at all
        return v2.Compose([
            v2.RandomResizedCrop(CROP, scale=(0.2, 1.0), antialias=True),
            v2.RandomHorizontalFlip(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    raise ValueError(name)


# --------------------------------------------------------------------------
# Model utilities (same behaviour as the starter)
# --------------------------------------------------------------------------
def resnet18_backbone(pretrained=True):
    """torchvision ResNet-18 with fc = Identity (512-d output). pretrained=True loads IMAGENET1K_V1."""
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    m.fc = nn.Identity()
    return m


def load_backbone(path):
    """Rebuild the embedding model from a checkpoint (starter's load_backbone)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    m = resnet18_backbone(pretrained=False)
    m.load_state_dict(ckpt["backbone"])
    head_sd = ckpt.get("head")
    if head_sd is not None:
        out_dim, in_dim = head_sd["weight"].shape
        head = nn.Linear(in_dim, out_dim, bias="bias" in head_sd)
        head.load_state_dict(head_sd)
        m = nn.Sequential(m, head)
    return m.to(device).eval()


@torch.no_grad()
def embed(model, dataset, batch_size=256):
    """Return (embeddings float32 [N, D], labels int64 [N]) in dataset order."""
    model = model.to(device).eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    feats, labels = [], []
    for x, y in loader:
        feats.append(model(x.to(device)).float().cpu())
        labels.append(y)
    return torch.cat(feats).numpy().astype(np.float32), torch.cat(labels).numpy()


class Evaluator:
    """Holds the deterministic eval datasets and the results file helpers."""

    def __init__(self, cub, splits):
        self.labels_all = cub["labels"]
        self.splits = splits
        self.sets = {name: CachedImages(idx, self.labels_all, eval_tf) for name, idx in splits.items()}

    def val_retrieval(self, model):
        emb, lab = embed(model, self.sets["val"])
        return retrieval_metrics(emb, lab)

    def evaluate_and_save(self, model, name, split="test", **meta):
        """Score one split and append it to results.json. Score 'test' once per final model."""
        emb, lab = embed(model, self.sets[split])
        metrics = retrieval_metrics(emb, lab)
        save_result(RESULTS_PATH, name, metrics, split=split, device=DEVICE_NAME, **meta)
        print(f"{name} [{split}]", {k: round(v, 4) for k, v in metrics.items()}, flush=True)
        return metrics

    def linear_probe(self, model, epochs=100, lr=1e-3, weight_decay=1e-4, batch_size=256, seed=0):
        """Starter's linear probe: frozen features, 100 seen species, official train/test images."""
        xtr, ytr = embed(model, self.sets["probe_train"])
        xte, yte = embed(model, self.sets["probe_test"])
        mu, sd = xtr.mean(0, keepdims=True), xtr.std(0, keepdims=True) + 1e-6
        xtr, xte = (torch.from_numpy((x - mu) / sd).to(device) for x in (xtr, xte))
        ytr, yte = torch.from_numpy(ytr).to(device), torch.from_numpy(yte).to(device)
        g = torch.Generator(device="cpu").manual_seed(seed)
        clf = nn.Linear(xtr.shape[1], 100).to(device)
        opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=weight_decay)
        for _ in range(epochs):
            perm = torch.randperm(len(xtr), generator=g).to(device)
            for s in range(0, len(xtr), batch_size):
                b = perm[s:s + batch_size]
                loss = F.cross_entropy(clf(xtr[b]), ytr[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            acc = lambda x, y: float((clf(x).argmax(1) == y).float().mean())  # noqa: E731
            return {"probe_acc": acc(xte, yte), "probe_train_acc": acc(xtr, ytr)}


# --------------------------------------------------------------------------
# Compute logging and checkpoints (starter format)
# --------------------------------------------------------------------------
def log_compute(run_name, purpose, minutes):
    new = not COMPUTE_LOG_PATH.exists()
    with open(COMPUTE_LOG_PATH, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["run_name", "purpose", "gpu", "minutes", "time"])
        w.writerow([run_name, purpose, DEVICE_NAME, f"{minutes:.3f}", time.strftime("%Y-%m-%d %H:%M")])


def checkpoint_state(backbone, method, epoch, projector=None, predictor=None, optimizer=None, scaler=None,
                     head=None, **extra):
    sd = lambda m: m.state_dict() if m is not None else None  # noqa: E731
    state = {"backbone": backbone.state_dict(), "projector": sd(projector), "predictor": sd(predictor),
             "method": method, "epoch": epoch, "optimizer": sd(optimizer), "scaler": sd(scaler)}
    if head is not None:
        state["head"] = head.state_dict()
    state.update(extra)
    return state


def save_checkpoint(path, **state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)
