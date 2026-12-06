""" TODO: File Headers
"""

import numpy as np

# Global Variables
TOTAL_DIGITS = 10

# Type Aliases
FPVector = np.typing.NDArray[np.float64]
IntVector = np.typing.NDArray[np.int64]
# [average, patterns, importance]
PCAOutput = tuple[FPVector, FPVector, FPVector]


# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = >
#                           Pure PCA
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = >
class PurePCA:
  """
  PurePCA: List of functions to perform PCA using NumPy's SVD

  Attributes:
    patterns : FPVector
      patterns[d] holds the top `k` patterns for digit d
  """

  patterns: FPVector

  def fit(self, images: FPVector, labels: IntVector, k=20) -> "PurePCA":
    """ Initialize a PerDigitPCA from training data in `images`. Entry point into the pure PCA model.

    Input:
      images : FPVector, input images to train on. Shape of (number of images, 784)
      labels : IntVector, input labels correlating with image in same position. Shape of (number of images,), labels
      k      : int, total patterns to keep (per digit)

    Returns:
      PerDigitPCA, the model itself (so you can write model = PerDigitPCA().fit(X, y))
    """
    patterns = [] #  np.empty(TOTAL_DIGITS)

    for currentDigit in range(TOTAL_DIGITS):
      # Extract only the elements of `images` belonging to this digit
      rowsForDigit = np.where(labels == currentDigit)[0]
      currentImages = images[rowsForDigit]

      # First two entries are U, and Sigma. We only need V^T, which contains the principal components
      _, _, Vt = np.linalg.svd(currentImages, full_matrices=False)

      kPatterns = Vt[:k]
      patterns.append(kPatterns)

    self.patterns = np.array(patterns)
    return self



  def predict(self, input: FPVector, maxPatterns: int | None = None) -> IntVector:
    """ Run (batch) infrence on `input`. Requires `fit` to have already trained this model.

    Input:
      input       : FPVector, input image to run infrence on. Shape of (number of images, 784)
      maxPatterns : int or None, total number of patterns to match (None means all available)

    Returns:
      IntVector, in the position of every submitted image is the predicted digit for that image
    """

    totalImages = input.shape[0]
    perImageScoring = np.empty((totalImages, TOTAL_DIGITS)) # Per digit score for each image, (#images, 10)

    for currentDigit in range(TOTAL_DIGITS):
      # Use all patterns if maxPatterns is undefined or larger than we have patterns. Otherwise, use maxPatterns
      storedPatternsForDigit = self.patterns[currentDigit].shape[0]
      if maxPatterns is None or maxPatterns > storedPatternsForDigit:
        patternCount = storedPatternsForDigit
      else:
        patternCount = maxPatterns

      currentPatterns = self.patterns[currentDigit][:patternCount]

      # Nested Array of m total scores for EACH of the input images 
      allPatternMatches = input @ currentPatterns.T
      allDigitScores = (allPatternMatches ** 2).sum(axis = 1)
      perImageScoring[:, currentDigit] = allDigitScores

    predictions = np.argmax(perImageScoring, axis=1)
    return predictions





# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = >
#                           Pure LDA
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = >
class PureLDA:
  """ TODO: Class Header
  """

  """ TODO: Function Header
  """
  def __init__(self, mean, P, X, y):
    self.mean, self.P = mean, P
    Zp = self.transform(X)
    self.centroids = np.stack([Zp[y == c].mean(axis=0) for c in range(TOTAL_DIGITS)])

  """ TODO: Function Header
  """
  def transform(self, X):
    return (X - self.mean) @ self.P

  """ TODO: Function Header
  """
  def predict(self, X):
    Z = self.transform(X)
    d2 = ((Z[:, None, :] - self.centroids[None, :, :]) ** 2).sum(axis=-1)
    return d2.argmin(axis=1)

  """ TODO: Function Header
  """
  def n_params(self):
    return self.mean.size + self.P.size + self.centroids.size


""" TODO: Function Header
"""
def scatter_matrices(Z, y):
  """Within-digit spread S_w and between-digit spread S_b.

  S_w: each image compared to its own digit's average.
  S_b: the ten digit averages compared to the overall average (weighted by count).
  """
  d = Z.shape[1]
  overall = Z.mean(axis=0)
  Sw = np.zeros((d, d))
  Sb = np.zeros((d, d))
  for c in range(TOTAL_DIGITS):
      Zc = Z[y == c]
      mc = Zc.mean(axis=0)
      D = Zc - mc
      Sw += D.T @ D
      diff = (mc - overall)[:, None]
      Sb += len(Zc) * (diff @ diff.T)
  return Sw, Sb

""" TODO: Function Header
"""
def lda_fit(Z, y, reg=0.0, n_dirs=9):
  """LDA: invert the within table, then ONE eigendecomposition."""
  within_table, between_table = scatter_matrices(Z, y)       # (d, d) each; d = 784 for pure LDA
  d = within_table.shape[0]

  # Optional nudge, same as before.
  if reg > 0:
      average_diagonal_entry = np.trace(within_table) / d
      within_table = within_table + reg * average_diagonal_entry * np.eye(d)

  # Refuse to invert a table that can't really be inverted.
  if np.linalg.cond(within_table) > 1e12:
      raise np.linalg.LinAlgError("within-digit spread matrix is singular; use PCA first or reg > 0")

  # The "divide by wobble" step, done as an actual inversion.
  within_inverse = np.linalg.inv(within_table)               # (d, d)
  scoring_table = within_inverse @ between_table             # (d, d), NOT symmetric

  # ONE eigendecomposition. eig (not eigh) because the table isn't symmetric.
  eigenvalues, eigenvectors = np.linalg.eig(scoring_table)   # (d,), (d, d)
  eigenvalues = eigenvalues.real                             # drop tiny imaginary leftovers
  eigenvectors = eigenvectors.real

  # Keep the 9 recipes with the largest eigenvalues.
  order = np.argsort(eigenvalues)[::-1][:n_dirs]
  recipes = eigenvectors[:, order]                           # (d, 9)
  top_eigenvalues = eigenvalues[order]                       # (9,)

  # Rescale each recipe so its wobble is exactly 1.
  for j in range(recipes.shape[1]):          # was: range(n_dirs)
      recipe = recipes[:, j]
      wobble = recipe @ within_table @ recipe
      recipes[:, j] = recipe / np.sqrt(wobble)

  return recipes, top_eigenvalues

""" TODO: Function Header
"""
def fit_lda(X, y, reg):
  """Model 2: LDA on raw pixels."""
  mean = X.mean(axis=0)
  P, _ = lda_fit(X - mean, y, reg=reg)
  return PureLDA(mean, P, X, y)



# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = >
#                           PCA + LDA
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = >
""" TODO: Function Header
"""
def fit_pca_lda(X, y, k, pca=None):
  """Model 3: PCA to k numbers, then LDA. The two steps collapse into one 784x9 matrix."""
  mean, comps, _ = pca if pca is not None else pca_fit(X)
  C = comps[:k]                                  # (k, 784)
  D, _ = lda_fit(pca_project(X, mean, C), y)     # (k, 9), no nudge needed
  return PureLDA(mean, C.T @ D, X, y)

""" TODO: Function Header
"""
def pca_fit(X):
  """ TODO: File header
  """
  mean = X.mean(axis=0)
  _, S, Vt = np.linalg.svd(X - mean, full_matrices=False)  # economy SVD
  return mean, Vt, S

""" TODO: Function Header
"""
def pca_project(X, mean, comps):
  """Projection: how strongly each image matches each component. (n, k)"""
  return (X - mean) @ comps.T



# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = >
#                    Helper Functions
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = >
""" TODO: Function Header
"""
def confusion_matrix(y_true, y_pred):
  M = np.zeros((TOTAL_DIGITS, TOTAL_DIGITS), dtype=int)
  np.add.at(M, (y_true, y_pred), 1)
  return M

""" TODO: Function Header
"""
def per_digit_accuracy(M):
  return np.diag(M) / M.sum(axis=1)
