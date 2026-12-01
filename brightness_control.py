"""EC601 Sprint 2 Experiment 02: darkness-stratified sensitivity/error analysis.

Place next to batch_experiment.py and run: python3 brightness_control.py
Requires numpy, Pillow, matplotlib and the original batch_experiment.py.

Controls for darkness by removing each variable's mean within 20
image-specific, equal-frequency darkness bins. This is a descriptive
within-bin association, not a causal estimate or a fidelity metric.
"""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from batch_experiment import (
    DATASET_DIR, OUTPUT_DIR, GAMMA, NOISE_STDS, SEEDS,
    load_rgb, pearson, save_csv,
)

CONTROL_DIR = OUTPUT_DIR.parent / 'brightness_control'
N_BINS = 20


def darkness_bins(darkness: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """Assign pixels to roughly equal-frequency darkness bins."""
    x = darkness.ravel().astype(np.float64)
    edges = np.quantile(x, np.linspace(0, 1, n_bins + 1))
    # Duplicated quantile edges are okay; some bins may be empty.
    return np.searchsorted(edges[1:-1], x, side='right')


def within_bin_correlation(sensitivity: np.ndarray, error: np.ndarray,
                           bins: np.ndarray) -> float:
    """Pearson correlation after centering S and E within darkness bins."""
    s = sensitivity.ravel().astype(np.float64).copy()
    e = error.ravel().astype(np.float64).copy()
    for b in np.unique(bins):
        mask = bins == b
        if mask.sum() < 2:
            continue
        s[mask] -= s[mask].mean()
        e[mask] -= e[mask].mean()
    return pearson(s, e)


def main() -> None:
    low_dir = DATASET_DIR / 'low'
    high_dir = DATASET_DIR / 'high'
    if not low_dir.is_dir() or not high_dir.is_dir():
        raise SystemExit(f'Dataset not found: {DATASET_DIR}')
    names = sorted({p.name for p in low_dir.glob('*.png')} &
                   {p.name for p in high_dir.glob('*.png')})
    if not names:
        raise SystemExit('No matched image pairs found.')
    CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, name in enumerate(names, 1):
        low = load_rgb(low_dir / name)
        high = load_rgb(high_dir / name)
        if low.shape != high.shape:
            print(f'Skipping {name}: shape mismatch')
            continue
        enhanced = np.power(low, GAMMA)
        error = np.mean(np.abs(enhanced - high), axis=2)
        darkness = 1.0 - np.mean(low, axis=2)
        bins = darkness_bins(darkness)
        for sigma in NOISE_STDS:
            for seed in SEEDS:
                rng = np.random.default_rng(
                    np.random.SeedSequence([seed, int(sigma * 1_000_000), i])
                )
                noise = rng.normal(0.0, sigma, size=low.shape).astype(np.float32)
                perturbed = np.clip(low + noise, 0.0, 1.0)
                sensitivity = np.mean(np.abs(np.power(perturbed, GAMMA) - enhanced), axis=2)
                rows.append({
                    'image': name,
                    'sigma': sigma,
                    'seed': seed,
                    'r_raw': pearson(sensitivity, error),
                    'r_within_darkness_bins': within_bin_correlation(sensitivity, error, bins),
                    'r_sensitivity_darkness': pearson(sensitivity, darkness),
                    'r_error_darkness': pearson(error, darkness),
                })
        print(f'[{i}/{len(names)}] {name}: complete')
    if not rows:
        raise SystemExit('No valid pairs processed.')
    save_csv(CONTROL_DIR / 'brightness_control_trials.csv', rows, list(rows[0]))

    # Each image, not each random seed, is the independent summary unit.
    per_image = []
    for sigma in NOISE_STDS:
        for name in sorted({r['image'] for r in rows}):
            sub = [r for r in rows if r['image'] == name and r['sigma'] == sigma]
            per_image.append({
                'image': name,
                'sigma': sigma,
                'r_raw': float(np.mean([r['r_raw'] for r in sub])),
                'r_within_darkness_bins': float(np.mean([r['r_within_darkness_bins'] for r in sub])),
            })
    save_csv(CONTROL_DIR / 'brightness_control_by_image.csv', per_image, list(per_image[0]))

    summary = []
    for sigma in NOISE_STDS:
        sub = [r for r in per_image if r['sigma'] == sigma]
        record = {'sigma': sigma, 'images': len(sub)}
        for metric in ('r_raw', 'r_within_darkness_bins'):
            values = np.asarray([r[metric] for r in sub], dtype=float)
            record[metric + '_mean'] = float(np.nanmean(values))
            record[metric + '_sd_across_images'] = float(np.nanstd(values, ddof=1))
        summary.append(record)
    save_csv(CONTROL_DIR / 'brightness_control_summary.csv', summary, list(summary[0]))

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for metric, label in [
        ('r_raw', 'Raw sensitivity–error'),
        ('r_within_darkness_bins', 'Within darkness bins'),
    ]:
        ax.errorbar([r['sigma'] for r in summary],
                    [r[metric + '_mean'] for r in summary],
                    yerr=[r[metric + '_sd_across_images'] for r in summary],
                    marker='o', capsize=4, label=label)
    ax.axhline(0, linewidth=0.8, color='gray')
    ax.set_xlabel('Input noise standard deviation (normalized RGB)')
    ax.set_ylabel('Mean within-image Pearson r ± SD across images')
    ax.set_title('LOL eval15 | Gamma 0.4 | Darkness-stratified comparison')
    ax.set_xticks(NOISE_STDS)
    ax.set_ylim(-1.05, 1.05)
    ax.legend()
    fig.tight_layout()
    fig.savefig(CONTROL_DIR / 'raw_vs_darkness_controlled.png', dpi=180)
    plt.close(fig)

    print(f'\nCompleted {len(rows)} trials across {len({r["image"] for r in rows})} images.')
    for r in summary:
        print(f'sigma={r["sigma"]:.3f}: raw r={r["r_raw_mean"]:+.3f}, '
              f'within-bin r={r["r_within_darkness_bins_mean"]:+.3f}')
    print(f'\nSaved results to: {CONTROL_DIR}')
    print('  brightness_control_trials.csv')
    print('  brightness_control_by_image.csv')
    print('  brightness_control_summary.csv')
    print('  raw_vs_darkness_controlled.png')
    print('\nNote: darkness-bin adjustment is descriptive; it does not establish reliability or causality.')


if __name__ == '__main__':
    main()
