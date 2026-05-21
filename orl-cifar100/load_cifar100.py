"""Load CIFAR-100 from the fast.ai image-folder mirror into numpy arrays.

The fast.ai tarball lays out images as `{split}/{superclass}/{fineclass}/{image}.png`
where {fineclass} corresponds to the 100 standard CIFAR-100 fine labels. We use the
fine-class folder name as the label, mapped to a stable 0..99 index by sorted order.
"""

import os
import time
from pathlib import Path

import numpy as np
from PIL import Image


DATA_ROOT = Path("/tmp/cifar100/cifar100")


def _gather(split: str):
    split_dir = DATA_ROOT / split
    fine_classes = sorted({p.name for p in split_dir.glob("*/*") if p.is_dir()})
    label_to_idx = {name: i for i, name in enumerate(fine_classes)}
    items = []
    for fine_dir in split_dir.glob("*/*"):
        if not fine_dir.is_dir():
            continue
        label = label_to_idx[fine_dir.name]
        for png in fine_dir.glob("*.png"):
            items.append((str(png), label))
    return items, fine_classes


def load_split(split: str):
    items, classes = _gather(split)
    n = len(items)
    X = np.empty((n, 32, 32, 3), dtype=np.uint8)
    y = np.empty((n,), dtype=np.int64)
    t0 = time.time()
    for i, (path, label) in enumerate(items):
        X[i] = np.asarray(Image.open(path).convert("RGB"))
        y[i] = label
        if (i + 1) % 10000 == 0:
            print(f"  {split}: loaded {i+1}/{n} in {time.time()-t0:.1f}s", flush=True)
    return X, y, classes


def load_or_cache(cache_dir: str = "/tmp/cifar100/cache"):
    os.makedirs(cache_dir, exist_ok=True)
    cache = Path(cache_dir) / "cifar100_fastai.npz"
    if cache.exists():
        print(f"Loading cache: {cache}", flush=True)
        d = np.load(cache, allow_pickle=True)
        return (
            d["X_train"], d["y_train"],
            d["X_test"], d["y_test"],
            list(d["classes"]),
        )
    print("Building CIFAR-100 numpy cache from fastai folder layout...", flush=True)
    X_train, y_train, classes_tr = load_split("train")
    X_test, y_test, classes_te = load_split("test")
    assert classes_tr == classes_te, "train/test class sets must match"
    np.savez_compressed(
        cache,
        X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test,
        classes=np.array(classes_tr, dtype=object),
    )
    print(f"Cached -> {cache}", flush=True)
    return X_train, y_train, X_test, y_test, classes_tr


if __name__ == "__main__":
    X_tr, y_tr, X_te, y_te, classes = load_or_cache()
    print("train:", X_tr.shape, y_tr.shape, "test:", X_te.shape, y_te.shape)
    print("first 5 classes:", classes[:5], "last 5:", classes[-5:])
    print("label range:", int(y_tr.min()), int(y_tr.max()))
