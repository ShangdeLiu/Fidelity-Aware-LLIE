# Experiment 03 final analysis

Read [Experiment03_Final_Report.md](Experiment03_Final_Report.md) for the Chinese
interpretation, numerical tables, limitations, and English report/presentation text.
The PNG and vector PDF show reference PSNR, primary correlations, and all 15
image-specific adjusted correlations. Panel C error bars are SD across seeds,
not confidence intervals.

From the repository root, reconstruct the derived CSVs, all numerical checks,
and figure using NumPy and Matplotlib:

```bash
python reports/Experiment03/analyze_experiment03.py \
  --inputs results/experiment03_full \
  --output results/experiment03_reanalysis
```

The script checks 108 summary means, SDs and bootstrap CIs, plus 18 paired
contrast means and CIs. It analyzes recorded outputs and does not rerun model
inference. The original upload containers are not required in this repository.

The original report and analysis_checks.json record the uploaded-file provenance.
A fresh reconstruction records hashes of the canonical CSV/JSON files instead;
this changes provenance metadata while preserving reconstructed numerical results.
