"""EC601 Experiment 03: paired Gamma / Retinexformer sensitivity analysis.

See README.md. Correlations describe association with paired-reference error;
they are not calibrated reliability, causal effects, or hallucination detection.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def correlation(x, y):
    # Always allocate: never silently center a caller's float64 array in place.
    x = np.asarray(x, dtype=np.float64).ravel().copy()
    y = np.asarray(y, dtype=np.float64).ravel().copy()
    if x.size != y.size:
        raise ValueError('Correlation inputs must have equal sizes')
    if x.size < 3 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        return float('nan')
    x -= x.mean()
    y -= y.mean()
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.clip(np.dot(x, y) / scale, -1, 1)) if scale > 1e-12 else float('nan')


def bin_labels(darkness, n_bins):
    x = np.asarray(darkness, dtype=np.float64).ravel()
    edges = np.quantile(x, np.linspace(0, 1, n_bins + 1))
    return np.searchsorted(edges[1:-1], x, side='right')


def residualize(x, bins):
    x = np.asarray(x, dtype=np.float64).ravel()
    bins = np.asarray(bins).ravel()
    _, inverse = np.unique(bins, return_inverse=True)
    counts = np.bincount(inverse)
    means = np.bincount(inverse, weights=x) / counts
    return x - means[inverse]  # singleton groups correctly have residual zero


def within_bins(s, e, bins):
    return correlation(residualize(s, bins), residualize(e, bins))


def noise_for(shape, name, sigma, seed):
    # Stable under changes to file ordering, subset selection, or model order.
    key = f'EC601-exp03-v1/{name}/{float(sigma).hex()}/{seed}'.encode()
    entropy = int.from_bytes(hashlib.sha256(key).digest()[:16], 'little')
    return np.random.default_rng(entropy).normal(0, sigma, shape).astype(np.float32)


def load_rgb(path):
    with Image.open(path) as im:
        if im.mode != 'RGB':
            raise ValueError(f'{path}: expected RGB image, got {im.mode}')
        return np.asarray(im, dtype=np.float32) / 255.0


def save_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def finite_mean(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else float('nan')


def interval(values, key, n_resamples):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    n = len(a)
    if n < 2:
        return n, finite_mean(a), float('nan'), float('nan'), float('nan')
    entropy = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little')
    rng = np.random.default_rng(entropy)
    # Resample images, never pixels or random-seed trials.
    samples = a[rng.integers(n, size=(n_resamples, n))].mean(axis=1)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return n, float(a.mean()), float(a.std(ddof=1)), float(lo), float(hi)


class Gamma:
    def __init__(self, gamma):
        self.gamma = gamma
        self.metadata = {'gamma': gamma, 'device': 'numpy-cpu'}

    def __call__(self, x):
        y = np.power(x, self.gamma)
        return y, 0.0


class Retinexformer:
    def __init__(self, repo, weights, device):
        import torch
        self.torch = torch
        self.device = device
        if device == 'auto':
            # CPU is the conservative fallback on Macs; use --device mps explicitly.
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        torch.manual_seed(60103)
        torch.use_deterministic_algorithms(True)
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        arch = Path(repo).resolve() / 'basicsr/models/archs/RetinexFormer_arch.py'
        config = Path(repo).resolve() / 'Options/RetinexFormer_LOL_v1.yml'
        if not arch.is_file() or not config.is_file() or not Path(weights).is_file():
            raise FileNotFoundError('Need official Retinexformer repo and LOL_v1.pth; see README.md')
        import yaml
        cfg = yaml.safe_load(config.read_text())['network_g'].copy()
        if cfg.pop('type') != 'RetinexFormer':
            raise ValueError('Unexpected network type in LOL-v1 configuration')
        spec = importlib.util.spec_from_file_location('ec601_retinexformer_arch', arch)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.model = module.RetinexFormer(**cfg)
        checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
        state = checkpoint['params']
        state = {k.removeprefix('module.'): v for k, v in state.items()}
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        commit = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'],
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', '-C', str(repo), 'status', '--porcelain'],
                               capture_output=True, text=True, check=True).stdout.strip()
        self.metadata = {'device': self.device, 'torch': torch.__version__,
                         'weights_sha256': digest(weights), 'repo_commit': commit,
                         'repo_dirty': bool(dirty), 'arch_sha256': digest(arch),
                         'config_sha256': digest(config), 'network_g': cfg,
                         'output_clip': [0, 1], 'GT_mean': False, 'self_ensemble': False}

    def __call__(self, x):
        torch = self.torch
        t = torch.from_numpy(x.transpose(2, 0, 1).copy()).unsqueeze(0).to(self.device)
        h, w = x.shape[:2]
        if min(h, w) < 4:
            raise ValueError('Images must have both dimensions >= 4')
        with torch.inference_mode():
            t = torch.nn.functional.pad(t, (0, (-w) % 4, 0, (-h) % 4), mode='reflect')
            out = self.model(t)[:, :, :h, :w]
            if not torch.isfinite(out).all():
                raise ValueError('Nonfinite model output')
            clipped = float(((out < 0) | (out > 1)).float().mean().cpu())
            y = out.clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
        return y, clipped


def gallery(path, low, high, enhanced, error, sensitivity, name, sigma):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    panels = [(low, 'Low-light input', None), (high, 'Paired reference', None),
              (enhanced, 'Enhanced (clipped RGB)', None),
              (error, 'Mean absolute reference difference', 'magma'),
              (sensitivity, f'Mean output change; sigma={sigma:g}', 'viridis'),
              (1 - low.mean(axis=2), 'Darkness = 1 - mean RGB', 'gray')]
    for ax, (data, label, cmap) in zip(axes.ravel(), panels):
        if cmap:
            # Fixed error/darkness scale; sensitivity scale explicitly shown by colorbar.
            kwargs = {'vmin': 0, 'vmax': 1} if cmap != 'viridis' else {'vmin': 0}
            artist = ax.imshow(data, cmap=cmap, **kwargs)
            fig.colorbar(artist, ax=ax, fraction=0.046)
        else:
            ax.imshow(data)
        ax.set_title(label, fontsize=9)
        ax.axis('off')
    fig.suptitle(name + ' | sensitivity is not a calibrated reliability map', fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(args):
    data = args.dataset.expanduser().resolve()
    low_dir, high_dir = data / 'low', data / 'high'
    if not low_dir.is_dir() or not high_dir.is_dir():
        raise ValueError(f'Expected low/ and high/ inside {data}')
    def names_in(p):
        return {x.name for x in p.iterdir() if x.is_file() and x.suffix.lower() == '.png'}
    low_names, high_names = names_in(low_dir), names_in(high_dir)
    if low_names != high_names:
        raise ValueError(f'Unmatched pairs: {sorted(low_names ^ high_names)}')
    names = sorted(low_names)
    if not names:
        raise ValueError('No paired PNG images')
    if args.limit:
        names = names[:args.limit]
    if len(names) != args.expected_images:
        raise ValueError(f'Expected {args.expected_images} images, got {len(names)}; '
                         'set --expected-images explicitly for a smoke/subset run')
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Output directory must be new or empty; use a new --output path')
    args.output.mkdir(parents=True, exist_ok=True)
    models = {}
    for name in args.models:
        models[name] = Gamma(args.gamma) if name == 'gamma' else Retinexformer(
            args.repo, args.weights, args.device)
    manifest = {'status': 'running', 'experiment': 'EC601-03-v1',
                'script_sha256': digest(Path(__file__)),
                'python': sys.version, 'platform': platform.platform(),
                'numpy': np.__version__, 'matplotlib': matplotlib.__version__,
                'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                'models': {k: v.metadata for k, v in models.items()}, 'images': [],
                'prespecified_primary': 'sigma=0.01, 20 bins, all pixels; arithmetic image-mean of seed-mean r',
                'primary_setting_included': 0.01 in args.sigmas,
                'inference': 'Exploratory image bootstrap; no pixel p-values; no causal or reliability claim'}
    def write_manifest():
        (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    write_manifest()
    trials, by_image, quality, diagnostics = [], [], [], []
    for index, name in enumerate(names):
        low, high = load_rgb(low_dir / name), load_rgb(high_dir / name)
        if low.shape != high.shape:
            raise ValueError(f'{name}: mismatched shapes, no resizing allowed')
        manifest['images'].append({'name': name, 'shape': list(low.shape),
                                   'low_sha256': digest(low_dir / name),
                                   'high_sha256': digest(high_dir / name)})
        darkness = 1 - low.mean(axis=2)
        binned = {k: bin_labels(darkness, k) for k in args.bins}
        for model_name, enhance in models.items():
            enhanced, base_clip = enhance(low)
            error = np.abs(enhanced - high).mean(axis=2)
            mse = float(np.mean((enhanced.astype(np.float64) - high) ** 2))
            quality.append({'image': name, 'model': model_name, 'mae_rgb': float(error.mean()),
                            'psnr_rgb': float(-10 * np.log10(mse)) if mse else float('inf'),
                            'base_output_clip_fraction': base_clip})
            for sigma in args.sigmas:
                accumulated = np.zeros_like(error, dtype=np.float64)
                selected = []
                for seed in args.seeds:
                    noise = noise_for(low.shape, name, sigma, seed)
                    noisy = low + noise
                    input_clip = float(np.mean((noisy < 0) | (noisy > 1)))
                    perturbed = np.clip(noisy, 0, 1)
                    out, output_clip = enhance(perturbed)
                    sensitivity = np.abs(out - enhanced).mean(axis=2)
                    accumulated += sensitivity
                    actual = float(np.sqrt(np.mean((perturbed - low).astype(np.float64) ** 2)))
                    diagnostics.append({'image': name, 'model': model_name, 'sigma': sigma,
                                        'seed': seed, 'input_clip_fraction': input_clip,
                                        'actual_input_rms': actual,
                                        'perturbed_output_clip_fraction': output_clip,
                                        'mean_sensitivity': float(sensitivity.mean()),
                                        'mean_sensitivity_per_sigma': float(sensitivity.mean() / sigma)})
                    masks = {'all': np.ones(error.shape, dtype=bool),
                             'interior_3sigma': np.all((low > 3*sigma) & (low < 1-3*sigma), axis=2)}
                    for mask_name, mask in masks.items():
                        s, e = sensitivity[mask], error[mask]
                        r_raw = correlation(s, e)
                        for k, labels in binned.items():
                            group = labels.reshape(error.shape)[mask]
                            _, counts = np.unique(group, return_counts=True)
                            row = {'image': name, 'model': model_name, 'sigma': sigma,
                                   'seed': seed, 'bins_requested': k, 'mask': mask_name,
                                   'pixels': int(mask.sum()), 'bins_occupied': len(counts),
                                   'min_bin_count': int(counts.min()) if len(counts) else 0,
                                   'r_raw': r_raw, 'r_within': within_bins(s, e, group)}
                            trials.append(row)
                            selected.append(row)
                mean_map = accumulated / len(args.seeds)
                for mask_name in ('all', 'interior_3sigma'):
                    mask = np.ones(error.shape, dtype=bool) if mask_name == 'all' else np.all(
                        (low > 3*sigma) & (low < 1-3*sigma), axis=2)
                    for k in args.bins:
                        sub = [r for r in selected if r['mask'] == mask_name and r['bins_requested'] == k]
                        rs = [r['r_within'] for r in sub]
                        finite = np.asarray(rs)[np.isfinite(rs)]
                        by_image.append({'image': name, 'model': model_name, 'sigma': sigma,
                                         'bins_requested': k, 'mask': mask_name,
                                         'pixels': int(mask.sum()),
                                         'valid_seeds': len(finite),
                                         'r_raw': finite_mean([r['r_raw'] for r in sub]),
                                         'r_within': finite_mean(rs),
                                         'r_within_sd_seeds': float(finite.std(ddof=1)) if len(finite)>1 else float('nan'),
                                         'r_within_mean_map': within_bins(mean_map[mask], error[mask],
                                                         binned[k].reshape(error.shape)[mask])})
                if index < args.gallery_images and sigma == args.gallery_sigma:
                    gallery(args.output / f'{model_name}_{Path(name).stem}_sigma{sigma:g}.png',
                            low, high, enhanced, error, mean_map, f'{model_name} | {name}', sigma)
                if args.save_maps:
                    np.savez_compressed(args.output / f'{model_name}_{Path(name).stem}_{sigma:g}.npz',
                                        sensitivity=mean_map.astype(np.float32), error=error,
                                        enhanced=enhanced, darkness=darkness)
            print(f'[{index+1}/{len(names)}] {name} / {model_name} complete', flush=True)
        write_manifest()
    save_csv(args.output / 'trial_results.csv', trials)
    save_csv(args.output / 'by_image.csv', by_image)
    save_csv(args.output / 'quality_by_image.csv', quality)
    save_csv(args.output / 'clipping_diagnostics.csv', diagnostics)
    summary, differences = [], []
    for sigma in args.sigmas:
        for k in args.bins:
            for mask in ('all', 'interior_3sigma'):
                for model in models:
                    sub = [r for r in by_image if r['sigma']==sigma and r['bins_requested']==k
                           and r['mask']==mask and r['model']==model]
                    for metric in ('r_raw', 'r_within', 'r_within_mean_map'):
                        key = f'{sigma}/{k}/{mask}/{model}/{metric}'
                        n, mean, sd, lo, hi = interval([r[metric] for r in sub], key, args.bootstrap)
                        summary.append({'model': model, 'sigma': sigma, 'bins_requested': k,
                                        'mask': mask, 'metric': metric, 'n_valid_images': n,
                                        'mean': mean, 'sd_images': sd, 'ci95_low': lo, 'ci95_high': hi})
                if set(models) == {'gamma', 'retinexformer'}:
                    sub = [r for r in by_image if r['sigma']==sigma and r['bins_requested']==k and r['mask']==mask]
                    lookup = {(r['model'], r['image']): r for r in sub}
                    vals = [lookup['retinexformer',name]['r_within'] - lookup['gamma',name]['r_within'] for name in names]
                    n, mean, sd, lo, hi = interval(vals, f'delta/{sigma}/{k}/{mask}', args.bootstrap)
                    differences.append({'sigma': sigma, 'bins_requested': k, 'mask': mask,
                                        'contrast': 'retinexformer_minus_gamma_r_within',
                                        'n_valid_pairs': n, 'mean_delta': mean, 'sd_delta_images': sd,
                                        'ci95_low': lo, 'ci95_high': hi})
    save_csv(args.output / 'summary.csv', summary)
    save_csv(args.output / 'paired_model_differences.csv', differences)
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {'gamma': 'tab:blue', 'retinexformer': 'tab:orange'}
    for model in models:
        for metric, style in [('r_raw', '--'), ('r_within', '-')]:
            rows = [r for r in summary if r['model']==model and r['metric']==metric
                    and r['bins_requested']==20 and r['mask']=='all']
            x, y = [r['sigma'] for r in rows], [r['mean'] for r in rows]
            ax.plot(x, y, style, marker='o', color=colors[model], label=f'{model}: {metric}')
            ax.fill_between(x, [r['ci95_low'] for r in rows], [r['ci95_high'] for r in rows],
                            color=colors[model], alpha=0.10)
    ax.axhline(0, color='gray', linewidth=0.8)
    ax.set(xlabel='Input Gaussian noise sigma (normalized encoded RGB)',
           ylabel='Mean per-image Pearson r\nShading: exploratory 95% image bootstrap CI',
           title=f'Experiment 03 | {data.name} | {len(names)} pairs | 20 darkness bins', ylim=(-1.05, 1.05))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output / 'model_comparison.png', dpi=160)
    plt.close(fig)
    manifest['status'] = 'completed'
    manifest['n_images'] = len(names)
    manifest['n_model_perturbation_trials'] = len(diagnostics)
    write_manifest()
    print(f'Completed: {args.output.resolve()}')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    p.add_argument('--dataset', type=Path, default=here.parent/'LOLdataset'/'eval15')
    p.add_argument('--output', type=Path, default=here/'results'/'experiment03')
    p.add_argument('--models', nargs='+', choices=['gamma', 'retinexformer'], default=['gamma', 'retinexformer'])
    p.add_argument('--repo', type=Path, default=here/'Retinexformer')
    p.add_argument('--weights', type=Path, default=here/'Retinexformer'/'pretrained_weights'/'LOL_v1.pth')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    p.add_argument('--gamma', type=float, default=0.4)
    p.add_argument('--sigmas', type=float, nargs='+', default=[0.005, 0.01, 0.02])
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--bins', type=int, nargs='+', default=[10, 20, 40])
    p.add_argument('--bootstrap', type=int, default=10000)
    p.add_argument('--expected-images', type=int, default=15)
    p.add_argument('--limit', type=int)
    p.add_argument('--gallery-images', type=int, default=1)
    p.add_argument('--gallery-sigma', type=float, default=0.01)
    p.add_argument('--save-maps', action='store_true')
    args = p.parse_args()
    if not (args.gamma > 0 and all(0 < s < 1/6 for s in args.sigmas)):
        p.error('gamma must be positive; sigmas must be >0 and <1/6')
    if any(k < 2 for k in args.bins) or 20 not in args.bins:
        p.error('--bins must contain 20 and values >=2')
    if args.bootstrap < 100 or args.expected_images < 1 or (args.limit is not None and args.limit < 1):
        p.error('Require bootstrap>=100, expected-images>=1, limit>=1')
    for key in ('models','sigmas','seeds','bins'):
        if len(set(getattr(args,key))) != len(getattr(args,key)):
            p.error(f'Duplicate --{key} values would double-count observations')
    return args


if __name__ == '__main__':
    try:
        run(parse_args())
    except (ValueError, FileNotFoundError, ImportError) as exc:
        raise SystemExit(str(exc)) from exc
