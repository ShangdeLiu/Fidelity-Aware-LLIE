# Fidelity-Aware Low-Light Image Enhancement

EC601 research project · Shangde Liu · Fall 2026

This project asks whether output sensitivity to small input perturbations can help photographers identify regions of an enhanced low-light image that deserve closer inspection. Sensitivity is an experimental signal; it is not a validated reliability or hallucination measure.

## Research progress

| Stage | Implementation | Finding |
|---|---|---|
| Initial pilot | `test_dataset.py` | One LOL image and gamma correction demonstrated the pipeline; sensitivity and reference error were negatively correlated. |
| Experiment 01 | `batch_experiment.py` | Extended gamma evaluation to 15 image pairs, 3 perturbation strengths and 3 seeds. |
| Experiment 02 | `brightness_control.py` | The strong negative association under gamma correction was substantially attenuated after within-darkness-bin centering. |
| Experiment 03 | `experiment03.py` | Compared gamma with pretrained Retinexformer using paired perturbations; better reference-based image quality did not establish a stable positive adjusted sensitivity–error association. |

Historical planning documents: [Sprint 1](SPRINT1.md), [team](TEAM.md), and the Sprint 1 presentation files in this repository. These describe the earlier stage; completed multi-image findings are summarized below.

## Experiment 03 results

Fifteen LOL eval15 pairs; gamma=0.4; sigma=0.005/0.01/0.02; seeds=0/1/2. Primary setting: sigma=0.01, 20 image-specific darkness bins, all pixels. The independent summary unit is the image, with seeds averaged within each image.

| Metric, mean across 15 images | Gamma | Retinexformer |
|---|---:|---:|
| RGB PSNR (dB), higher is better | 14.59 | 25.16 |
| RGB MAE, lower is better | 0.1840 | 0.0468 |
| Raw sensitivity–reference-error Pearson r | -0.4657 | +0.1123 |
| Within-darkness-bin Pearson r | +0.0061 | +0.0073 |
| Exploratory 95% image-bootstrap CI for adjusted r | [-0.0076, +0.0204] | [-0.0311, +0.0453] |

Retinexformer improved PSNR and MAE on all 15 images. Its adjusted associations were positive on 7 images and negative on 8; the image mean does not imply that each image has no association. The primary paired difference in adjusted r was +0.0013 (95% CI: -0.0396 to +0.0424).

![Experiment 03 quality and association results](reports/Experiment03/Experiment03_results.png)

The [final report](reports/Experiment03/Experiment03_Final_Report.md) contains robustness analyses, clipping diagnostics, limitations, and English report/presentation text. [Analysis instructions](reports/Experiment03/README.md) explain how to reconstruct the numerical checks and figure.

## Interpretation and limitations

- The primary analysis did not establish a consistent positive association beyond coarse input-darkness strata. It does not prove sensitivity universally useless or the true association exactly zero.
- Gaussian noise is added to normalized encoded RGB, then clipped to [0,1]. At sigma=0.01, an average 7.10% of input RGB components were clipped. This is a finite perturbation response, not a calibrated sensor-noise uncertainty.
- Some interior-mask comparisons showed exploratory differences. The mask changes the evaluated pixel population, and supplementary comparisons were not corrected for multiple testing.
- Paired-reference differences may reflect exposure, color, alignment, and noise differences. They are a fidelity proxy, not hallucination ground truth.
- Fifteen evaluation images provide limited coverage. Image-bootstrap intervals are exploratory and depend on image-level sampling assumptions.

## Dataset layout

Obtain the LOL dataset separately. The scripts use this sibling-directory layout:

```text
601/
  LOLdataset/
    eval15/
      low/
      high/
  Fidelity-Aware-LLIE/
    test_dataset.py
    batch_experiment.py
    brightness_control.py
    experiment03.py
```

The repository directory may also be named `Fidelity_Aware_LLIE_GitHub`. For Experiment 03, override the path with `--dataset /absolute/path/to/eval15`. Experiments 01/02 import their dataset settings from `batch_experiment.py`.

Original dataset: [Deep Retinex Decomposition for Low-Light Enhancement](https://github.com/weichen582/RetinexNet).

## Installation

Use Python 3.11 or newer for the pinned PyTorch environment. The reported Mac run used Python 3.14.7, PyTorch 2.15.0, NumPy 2.5.5, and Matplotlib 3.11.2.

```bash
python3 -m venv .venv_exp03
source .venv_exp03/bin/activate
python -m pip install -r requirements.txt
```

Gamma-only evaluation requires NumPy, Pillow, and Matplotlib:

```bash
python batch_experiment.py
python brightness_control.py
python experiment03.py --models gamma --output results/experiment03_gamma_reproduction
```

For Retinexformer, install the additional dependencies:

```bash
python -m pip install -r requirements-experiment03.txt
git clone https://github.com/caiyuanhao1998/Retinexformer.git
git -C Retinexformer checkout 2dd9ae05f34a34e2df3b955f743215ac3cda0f82
mkdir -p Retinexformer/pretrained_weights
curl --fail --location --retry 3 \
  https://huggingface.co/CaiYuanhao/Retinexformer/resolve/main/LOL_v1.pth \
  --output Retinexformer/pretrained_weights/LOL_v1.pth
```

Expected weight SHA-256:

```text
9b4810dc51322fab70be8658ee0ad1df64a54aa814497b7849767baa2ff32cd1
```

Confirm it with `shasum -a 256 Retinexformer/pretrained_weights/LOL_v1.pth`. Use the checkpoint whose hash matches the recorded value. The evaluator reads the official LOL-v1 architecture configuration, loads the checkpoint strictly, and records source, config, weight, and image hashes. GT-mean correction and self-ensemble are disabled.

## Run Experiment 03

Start with a one-image CPU check:

```bash
python experiment03.py --limit 1 --expected-images 1 --sigmas 0.01 --seeds 0 \
  --device cpu --output results/experiment03_smoke_reproduction
```

For an Apple Silicon Mac with MPS available, reproduce the reported device setting:

```bash
python experiment03.py --device mps --output results/experiment03_reproduction
```

For CUDA or CPU, use `--device auto`. Device and library changes may cause numerical differences. The implementation requests deterministic algorithms; the report does not claim verified bitwise equivalence across devices. Choose a new output directory for each run; the script refuses an existing nonempty output directory.

## Recorded experiment outputs

| Directory | Content |
|---|---|
| `results/batch_gamma/` | Experiment 01 trials, per-sigma summary and plot |
| `results/brightness_control/` | Experiment 02 trial/per-image summaries and plot |
| `results/experiment03_full/` | Experiment 03 image/seed results, paired contrasts, clipping diagnostics and manifest |
| `reports/Experiment03/` | Final analysis report, publication figures, derived tables and reconstruction script |

Data, pretrained checkpoints, the third-party Retinexformer checkout, and Python environments are obtained locally. `.gitignore` excludes those from version control.

## Next research question

A future validation should compare brightness-only and brightness-plus-sensitivity predictors on held-out images/scenes, with perturbation and boundary handling fixed before evaluation. That prediction study is not part of the completed association analysis.
