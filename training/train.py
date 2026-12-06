"""Train, evaluate and export all three models.

    python training/train.py        (downloads MNIST on the first run)

1. Split the training set into train / validation and sweep each model's setting
   (m for per-digit PCA, reg for LDA, k for PCA+LDA). Pick the best on validation.
2. Refit each model on the full training set with its chosen setting.
3. Report test accuracy (overall + per digit), confusion matrices and model size.
4. Export the learned parameters to JSON for the web app, plus test vectors
   so the TypeScript port can be checked against Python.
5. Save figures for the report.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import figures
from data import load_mnist, train_val_split
from models import (PurePCA, confusion_matrix, fit_lda, fit_pca_lda, lda_fit,
                    pca_lda_fit, per_digit_accuracy)

M_GRID = [1, 5, 10, 20, 50, 100, 150, 200]
K_GRID = [1, 5, 10, 20, 50, 100, 150, 200]
REG_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 0.3, 1, 3, 10]

ROOT = Path(__file__).resolve().parent.parent


def acc(model_pred, y):
    return float(np.mean(model_pred == y))


def sweep_settings(Xtr, ytr, Xval, yval):
    print("\n== Choosing settings on the validation split ==")
    sweep = {}

    pd = PurePCA().fit(Xtr, ytr, k=max(M_GRID))
    sweep["per_digit_pca"] = [(m, acc(pd.predict(Xval, m), yval)) for m in M_GRID]

    # Show the failure that motivates the project: plain LDA on raw pixels.
    try:
        lda_fit(Xtr - Xtr.mean(axis=0), ytr, reg=0.0)
        print("  LDA on raw pixels with no nudge: unexpectedly succeeded")
    except np.linalg.LinAlgError as e:
        print(f"  LDA on raw pixels with no nudge FAILS as expected: {e}")

    sweep["lda"] = [(r, acc(fit_lda(Xtr, ytr, r).predict(Xval), yval)) for r in REG_GRID]

    pca = pca_lda_fit(Xtr)  # one SVD, reused for every k
    sweep["pca_lda"] = [(k, acc(fit_pca_lda(Xtr, ytr, k, pca).predict(Xval), yval)) for k in K_GRID]

    for name, rows in sweep.items():
        print(f"  {name:14s} " + "  ".join(f"{x:g}: {a:.2%}" for x, a in rows))
    best = {name: max(rows, key=lambda r: r[1])[0] for name, rows in sweep.items()}
    print(f"  chosen: m = {best['per_digit_pca']}, reg = {best['lda']:g}, k = {best['pca_lda']}")
    return sweep, best


def flat(arr):
    """Flatten to a JSON-friendly dict, 6 significant digits per number."""
    arr = np.asarray(arr)
    return {"shape": list(arr.shape), "data": [float(f"{v:.6g}") for v in arr.ravel()]}


def export(models, settings, Xte, yte, out_dir, n_vectors=25):
    out_dir.mkdir(parents=True, exist_ok=True)
    pd, lda, pl = models["per_digit_pca"], models["lda"], models["pca_lda"]
    files = {
        "per_digit_pca.json": {"type": "per_digit_pca", "m": settings["per_digit_pca"],
                               "bases": flat(pd.patterns)},
        "lda.json": {"type": "projection", "reg": settings["lda"], "mean": flat(lda.mean),
                     "weights": flat(lda.eigenvectors.T), "centroids": flat(lda.centroids)},
        "pca_lda.json": {"type": "projection", "k": settings["pca_lda"], "mean": flat(pl.mean),
                         "weights": flat(pl.eigenvectors.T), "centroids": flat(pl.centroids)},
    }
    common = {"input": "28x28 row-major, white digit on black, pixel values divided by 255"}
    for name, payload in files.items():
        with open(out_dir / name, "w") as f:
            json.dump({**common, **payload}, f, separators=(",", ":"))
        print(f"  wrote {out_dir / name} ({(out_dir / name).stat().st_size / 1024:.0f} KB)")

    # Test vectors: raw 0-255 pixels and each model's Python prediction.
    rng = np.random.default_rng(1)
    idx = rng.choice(len(yte), n_vectors, replace=False)
    Xs = Xte[idx]
    vectors = {
        "pixels_0_255": np.rint(Xs * 255).astype(int).tolist(),
        "true_label": yte[idx].tolist(),
        "expected": {name: m.predict(Xs).tolist() for name, m in models.items()},
    }
    with open(out_dir / "test_vectors.json", "w") as f:
        json.dump(vectors, f, separators=(",", ":"))
    print(f"  wrote {out_dir / 'test_vectors.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "mnist"))
    ap.add_argument("--export-dir", default=str(ROOT / "docs" / "models"))
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    args = ap.parse_args()
    results_dir = Path(args.results_dir); results_dir.mkdir(parents=True, exist_ok=True)

    Xtrain, ytrain, Xtest, ytest = load_mnist(args.data_dir)
    print(f"Loaded {len(ytrain)} training and {len(ytest)} test images")

    sweep, best = sweep_settings(*train_val_split(Xtrain, ytrain))

    print("\n== Refitting on the full training set ==")
    t = time.time()
    pca_full = pca_lda_fit(Xtrain)
    models = {
        "per_digit_pca": PurePCA().fit(Xtrain, ytrain, k=best["per_digit_pca"]),
        "lda": fit_lda(Xtrain, ytrain, best["lda"]),
        "pca_lda": fit_pca_lda(Xtrain, ytrain, best["pca_lda"], pca_full),
    }
    print(f"  done in {time.time() - t:.1f}s")

    print("\n== Test results ==")
    labels = {"per_digit_pca": "Per-digit PCA", "lda": "LDA (pixels)", "pca_lda": "PCA + LDA"}
    pure_lda_size = models["lda"].mean.size + models["lda"].eigenvectors.size + models["lda"].centroids.size
    pca_lda_size = models["pca_lda"].mean.size + models["pca_lda"].eigenvectors.size + models["pca_lda"].centroids.size

    sizes = {"per_digit_pca": models["per_digit_pca"].patterns.size,
             "lda": pure_lda_size, "pca_lda": pca_lda_size}
    summary, mats = {"settings": best, "sweep": sweep, "test": {}}, {}
    header = f"| {'model':14s} | overall | " + " | ".join(f"  {d}  " for d in range(10)) + " | stored numbers |"
    lines = [header, "|" + "---|" * 13]
    for name, model in models.items():
        t = time.time()
        pred = model.predict(Xtest)
        ms_per = (time.time() - t) / len(ytest) * 1000
        M = confusion_matrix(ytest, pred)
        mats[labels[name]] = M
        pda = per_digit_accuracy(M)
        summary["test"][name] = {"accuracy": acc(pred, ytest), "per_digit": pda.tolist(),
                                 "confusion": M.tolist(), "stored_numbers": int(sizes[name]),
                                 "ms_per_image_python": ms_per}
        lines.append(f"| {labels[name]:14s} | {acc(pred, ytest):6.2%} | "
                     + " | ".join(f"{a:5.1%}" for a in pda) + f" | {sizes[name]:,} |")
    table = "\n".join(lines)
    print(table)
    (results_dir / "results_table.md").write_text(table + "\n")
    with open(results_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)

    print("\n== Exporting parameters for the web app ==")
    export(models, best, Xtest, ytest, Path(args.export_dir))

    print("\n== Figures ==")
    mean, comps, _ = pca_full
    figures.components(comps, results_dir / "pca_components.png")
    figures.lda_weights(models["pca_lda"].eigenvectors, results_dir / "pca_lda_weights.png",
                        "PCA + LDA weight images (what each of the 9 directions looks for)")
    figures.lda_weights(models["lda"].eigenvectors, results_dir / "lda_weights.png",
                        "Raw-pixel LDA weight images")
    figures.scatter_2d((Xtest - mean) @ comps[:2].T, models["pca_lda"].transform(Xtest), ytest,
                       results_dir / "scatter_2d.png")
    figures.sweeps(sweep, results_dir / "sweeps.png")
    figures.confusions(mats, results_dir / "confusion.png")
    figures.explain_mistakes(models["pca_lda"], Xtest, ytest, results_dir / "explain_mistakes.png")
    print(f"  saved to {results_dir}/")


if __name__ == "__main__":
    main()
