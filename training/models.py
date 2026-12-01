"""The three classifiers, written from scratch with NumPy's SVD and eigendecomposition.

1. PerDigitPCA  - Project 1's method: one SVD per digit; the label is the digit
                  whose patterns rebuild the image with the least error.
2. LDA          - multi-class LDA directly on the 784 pixels (needs regularization).
3. PCA + LDA    - shared PCA down to k numbers, then LDA on those.

Models 2 and 3 end up in the same final form, a ProjectionClassifier:
    x  ->  (x - mean) @ P  ->  9 numbers  ->  closest digit average
"""
import numpy as np

N_CLASSES = 10


# ---------------------------------------------------------------------------
# PCA (via SVD)
# ---------------------------------------------------------------------------
def pca_fit(X):
    """Shared PCA over all training images.

    Returns the average image (784,) and ALL principal components (784, 784),
    sorted from most to least important. Callers keep the top k with comps[:k].

    We take the SVD of the centered data directly rather than an eigendecomposition
    of X^T X: forming X^T X squares the singular values and loses precision on
    the small ones.
    """
    mean = X.mean(axis=0)
    _, S, Vt = np.linalg.svd(X - mean, full_matrices=False)  # economy SVD
    return mean, Vt, S


def pca_project(X, mean, comps):
    """Projection: how strongly each image matches each component. (n, k)"""
    return (X - mean) @ comps.T


class PerDigitPCA:
    """Project 1's subspace classifier.

    For each digit, the top-m right singular vectors of that digit's training
    images (uncentered, as in Project 1) form its patterns B_d (m x 784).

    Rebuilding error:  ||x - B_d^T B_d x||^2 = ||x||^2 - ||B_d x||^2,
    so the digit with the smallest error is the one with the largest ||B_d x||^2.
    That shortcut is also what the browser uses.
    """

    def fit(self, X, y, m_max=20):
        self.bases = np.stack(
            [np.linalg.svd(X[y == d], full_matrices=False)[2][:m_max] for d in range(N_CLASSES)]
        )  # (10, m_max, 784)
        return self

    def predict(self, X, m=None):
        m = m or self.bases.shape[1]
        scores = np.stack([((X @ B[:m].T) ** 2).sum(axis=1) for B in self.bases], axis=1)
        return scores.argmax(axis=1)


# ---------------------------------------------------------------------------
# LDA (via eigendecomposition)
# ---------------------------------------------------------------------------
def scatter_matrices(Z, y):
    """Within-digit spread S_w and between-digit spread S_b.

    S_w: each image compared to its own digit's average.
    S_b: the ten digit averages compared to the overall average (weighted by count).
    """
    d = Z.shape[1]
    overall = Z.mean(axis=0)
    Sw = np.zeros((d, d))
    Sb = np.zeros((d, d))
    for c in range(N_CLASSES):
        Zc = Z[y == c]
        mc = Zc.mean(axis=0)
        D = Zc - mc
        Sw += D.T @ D
        diff = (mc - overall)[:, None]
        Sb += len(Zc) * (diff @ diff.T)
    return Sw, Sb


def lda_fit(Z, y, reg=0.0, n_dirs=N_CLASSES - 1):
    """Solve S_b v = lambda S_w v and return the top n_dirs directions (d, n_dirs).

    reg adds a small "nudge" to the diagonal of S_w, scaled to its average
    diagonal entry, so a singular S_w becomes invertible.

    Solved with two symmetric eigendecompositions (NumPy only):
      1. eigh(S_w) = Q diag(w) Q^T.  Let W = Q diag(w)^(-1/2), so W^T S_w W = I.
      2. Substituting v = W u turns S_b v = lambda S_w v into the ordinary
         symmetric problem (W^T S_b W) u = lambda u, solved with eigh.
    Each eigenvalue is the ratio between-digit / within-digit spread along its direction.
    """
    Sw, Sb = scatter_matrices(Z, y)
    d = Sw.shape[0]
    if reg > 0:
        Sw = Sw + reg * (np.trace(Sw) / d) * np.eye(d)

    w, Q = np.linalg.eigh(Sw)
    if w.min() <= 1e-10 * w.max():
        raise np.linalg.LinAlgError(
            f"within-digit spread matrix is singular ({np.sum(w <= 1e-10 * w.max())} "
            "directions with ~zero spread); use PCA first or reg > 0"
        )
    W = Q / np.sqrt(w)
    lam, U = np.linalg.eigh(W.T @ Sb @ W)
    order = np.argsort(lam)[::-1][:n_dirs]
    return W @ U[:, order], lam[order]


class ProjectionClassifier:
    """Shared final form of the LDA and PCA+LDA models.

    mean (784,), P (784, 9), centroids (10, 9) = each digit's average after projecting.
    """

    def __init__(self, mean, P, X, y):
        self.mean, self.P = mean, P
        Zp = self.transform(X)
        self.centroids = np.stack([Zp[y == c].mean(axis=0) for c in range(N_CLASSES)])

    def transform(self, X):
        return (X - self.mean) @ self.P

    def predict(self, X):
        Z = self.transform(X)
        d2 = ((Z[:, None, :] - self.centroids[None, :, :]) ** 2).sum(axis=-1)
        return d2.argmin(axis=1)

    def n_params(self):
        return self.mean.size + self.P.size + self.centroids.size


def fit_lda(X, y, reg):
    """Model 2: LDA on raw pixels."""
    mean = X.mean(axis=0)
    P, _ = lda_fit(X - mean, y, reg=reg)
    return ProjectionClassifier(mean, P, X, y)


def fit_pca_lda(X, y, k, pca=None):
    """Model 3: PCA to k numbers, then LDA. The two steps collapse into one 784x9 matrix."""
    mean, comps, _ = pca if pca is not None else pca_fit(X)
    C = comps[:k]                                  # (k, 784)
    D, _ = lda_fit(pca_project(X, mean, C), y)     # (k, 9), no nudge needed
    return ProjectionClassifier(mean, C.T @ D, X, y)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def confusion_matrix(y_true, y_pred):
    M = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
    np.add.at(M, (y_true, y_pred), 1)
    return M


def per_digit_accuracy(M):
    return np.diag(M) / M.sum(axis=1)
