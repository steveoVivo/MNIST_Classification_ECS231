"""Loading MNIST.

Downloads the original MNIST release (LeCun, Cortes & Burges: 60,000 training /
10,000 test images) on first run and caches it in data/mnist/. These are the same
four files torchvision and Keras use (checked against torchvision's MD5 sums), and
the standard train/test split behind published MNIST benchmark results.

Images are stored row-major, so reshape(28, 28) shows the digit upright.
"""
import gzip
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",       # torchvision's mirror
    "https://raw.githubusercontent.com/fgnt/mnist/master/",
    "http://yann.lecun.com/exdb/mnist/",                     # original site (often down)
]
FILES = {  # name -> MD5 (same as torchvision)
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def _md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def _download(name, md5, folder):
    path = folder / name
    if path.exists() and _md5(path) == md5:
        return path
    for base in MIRRORS:
        try:
            print(f"  downloading {name} from {base}")
            urllib.request.urlretrieve(base + name, path)
            if _md5(path) == md5:
                return path
            print("    checksum mismatch, trying next mirror")
        except Exception as e:  # network error: try the next mirror
            print(f"    failed ({e}), trying next mirror")
    raise RuntimeError(f"Could not download {name}. Place the file in {folder} manually.")


def _read_images(path):
    return np.frombuffer(gzip.open(path).read(), np.uint8, offset=16).reshape(-1, 784)


def _read_labels(path):
    return np.frombuffer(gzip.open(path).read(), np.uint8, offset=8).astype(np.int64)


def load_mnist(folder):
    """Return Xtrain, ytrain, Xtest, ytest. Pixels are scaled to [0, 1]."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    p = {name: _download(name, md5, folder) for name, md5 in FILES.items()}
    Xtr = _read_images(p["train-images-idx3-ubyte.gz"]).astype(np.float64) / 255.0
    ytr = _read_labels(p["train-labels-idx1-ubyte.gz"])
    Xte = _read_images(p["t10k-images-idx3-ubyte.gz"]).astype(np.float64) / 255.0
    yte = _read_labels(p["t10k-labels-idx1-ubyte.gz"])
    return Xtr, ytr, Xte, yte


def train_val_split(X, y, val_frac=1 / 6, seed=0):
    """Hold out part of the training set to choose settings (k, m, reg).

    The test set is only used once, for the final reported numbers.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    n_val = int(len(y) * val_frac)
    val, tr = idx[:n_val], idx[n_val:]
    return X[tr], y[tr], X[val], y[val]
