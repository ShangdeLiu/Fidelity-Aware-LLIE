"""EC601 Sprint 2: paired LOL eval15 gamma-baseline sensitivity experiment.

Run from VS Code terminal:
    python3 batch_experiment.py

Requirements: numpy, Pillow, matplotlib.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR.parent / "LOLdataset" / "eval15"
OUTPUT_DIR = PROJECT_DIR / "results" / "batch_gamma"
GAMMA = 0.4
NOISE_STDS = (0.005, 0.01, 0.02)
SEEDS = (0, 1, 2)


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    x -= x.mean()
    y -= y.mean()
    denom = np.sqrt(np.dot(x, x) * np.dot(y, y))
    return float(np.dot(x, y) / denom) if denom > 1e-12 else float("nan")


def save_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    low_dir = DATASET_DIR / "low"
    high_dir = DATASET_DIR / "high"
    if not low_dir.is_dir() or not high_dir.is_dir():
        raise SystemExit(f"Dataset not found at {DATASET_DIR}. Check folder locations.")

    low_names = {p.name for p in low_dir.glob("*.png")}
    high_names = {p.name for p in high_dir.glob("*.png")}
    names = sorted(low_names & high_names)
    if not names:
        raise SystemExit("No matched .png pairs found in eval15/low and eval15/high.")
    if low_names != high_names:
        print("Warning: unmatched files:", sorted(low_names ^ high_names))
    print(f"Found {len(names)} matched pairs in {DATASET_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for i, name in enumerate(names, 1):
        low = load_rgb(low_dir / name)
        high = load_rgb(high_dir / name)
        if low.shape != high.shape:
            print(f"Skipping {name}: mismatched shapes {low.shape} vs {high.shape}")
            continue

        enhanced = np.power(low, GAMMA)
        error = np.mean(np.abs(enhanced - high), axis=2)
        darkness = 1.0 - np.mean(low, axis=2)
        r_error_darkness = pearson(error, darkness)

        for sigma in NOISE_STDS:
            for seed in SEEDS:
                # The same seed is repeatable across runs; each image has a
                # distinct stream so results do not depend on loop ordering.
                rng = np.random.default_rng(np.random.SeedSequence([seed, int(sigma * 1_000_000), i]))
                noise = rng.normal(0.0, sigma, size=low.shape).astype(np.float32)
                perturbed = np.clip(low + noise, 0.0, 1.0)
                enhanced_perturbed = np.power(perturbed, GAMMA)
                sensitivity = np.mean(np.abs(enhanced_perturbed - enhanced), axis=2)
                rows.append({
                    "image": name,
                    "sigma": sigma,
                    "seed": seed,
                    "r_sensitivity_error": pearson(sensitivity, error),
                    "r_sensitivity_darkness": pearson(sensitivity, darkness),
                    "r_error_darkness": r_error_darkness,
                    "mean_sensitivity": float(sensitivity.mean()),
                    "mean_error": float(error.mean()),
                    "mean_darkness": float(darkness.mean()),
                })
        print(f"[{i}/{len(names)}] {name}: complete")

    if not rows:
        raise SystemExit("No valid image pairs were processed.")
    columns = list(rows[0])
    save_csv(OUTPUT_DIR / "trial_results.csv", rows, columns)

    metrics = ["r_sensitivity_error", "r_sensitivity_darkness", "r_error_darkness"]
    summary = []
    for sigma in NOISE_STDS:
        subset = [r for r in rows if r["sigma"] == sigma]
        # Aggregate 3 seeds per image first. The 3 seeds are repeated
        # measurements, not independent image samples.
        image_means = {}
        for name in sorted({r["image"] for r in subset}):
            image_rows = [r for r in subset if r["image"] == name]
            image_means[name] = {
                metric: float(np.mean([r[metric] for r in image_rows]))
                for metric in metrics
            }
        result = {"sigma": sigma, "images": len(image_means), "trials": len(subset)}
        for metric in metrics:
            vals = np.array([v[metric] for v in image_means.values()], dtype=float)
            result[metric + "_mean"] = float(np.nanmean(vals))
            result[metric + "_sd_across_images"] = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary.append(result)

    save_csv(OUTPUT_DIR / "summary_by_sigma.csv", summary, list(summary[0]))

    labels = {
        "r_sensitivity_error": "Sensitivity vs Error",
        "r_sensitivity_darkness": "Sensitivity vs Darkness",
        "r_error_darkness": "Error vs Darkness",
    }
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for metric in metrics:
        means = [r[metric + "_mean"] for r in summary]
        sds = [r[metric + "_sd_across_images"] for r in summary]
        ax.errorbar(NOISE_STDS, means, yerr=sds, marker="o", capsize=4, label=labels[metric])
    ax.axhline(0, linewidth=0.8, color="gray")
    ax.set_xlabel("Input perturbation noise std (normalized RGB)")
    ax.set_ylabel("Mean Pearson correlation across images ± SD")
    ax.set_title("LOL eval15 | Gamma 0.4 | 3 seeds per image")
    ax.set_xticks(NOISE_STDS)
    ax.set_ylim(-1.05, 1.05)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "correlations_by_sigma.png", dpi=180)
    plt.close(fig)

    print(f"\nCompleted {len(rows)} trials across {len({r['image'] for r in rows})} images.")
    for s in summary:
        print(f"sigma={s['sigma']:.3f}: r(S,E)={s['r_sensitivity_error_mean']:+.3f}, "
              f"r(S,D)={s['r_sensitivity_darkness_mean']:+.3f}, "
              f"r(E,D)={s['r_error_darkness_mean']:+.3f}")
    print(f"\nSaved results to: {OUTPUT_DIR}")
    print("  trial_results.csv")
    print("  summary_by_sigma.csv")
    print("  correlations_by_sigma.png")
    print("\nCaution: these are pixel-level correlations; the chart SD is across images, not a confidence interval.")


if __name__ == "__main__":
    main()
