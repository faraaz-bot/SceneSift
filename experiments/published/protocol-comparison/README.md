# Rank correlation under published evaluation protocols

SceneSift uses the same fixed classical scoring and clip selection as the main benchmark. This experiment changes how its predictions are presented to the evaluator. The published rows come from the papers' tables.

- **Otani et al., TVSum:** Project SceneSift's overlapping clip scores onto frames, correlate with each annotator's full frame-level importance vector, then average across annotators and across videos. The official TVSum MATLAB labels agree with the TSV labels up to per-rater scaling, which preserves ranks. Recomputing pairwise human agreement recovered the paper's 0.177 Kendall τ-b and 0.204 Spearman ρ to three decimals. [Evaluation notebook](https://raw.githubusercontent.com/mayu-ot/rethinking-evs/master/notebooks/rank%20order%20statistics.ipynb)
- **CSTA, TVSum:** Use the same frame predictions and retain indices 0, 15, 30, and so on, matching the released evaluator. The CSTA annotation TSV matches the official TSV byte for byte. [Label loader](https://github.com/thswodnjs3/CSTA/blob/master/utils.py#L119-L139) · [Evaluation code](https://github.com/thswodnjs3/CSTA/blob/master/evaluation_metrics.py)
- **CSTA, SumMe:** Mark each frame as kept or skipped in SceneSift's 15% reel. Correlate that vector with the average of the preprocessed human frame masks supplied to CSTA. These masks differ from the original continuous SumMe user scores. SceneSift uses its own clip selection to produce the binary vector. [Inference code](https://github.com/thswodnjs3/CSTA/blob/master/inference.py#L68-L79) · [Preprocessed benchmark archive](https://zenodo.org/records/4884870)

The prediction adapter converts TVSum frame indices to seconds using each video's reported frame rate and the annotation vector length. In SumMe it uses the original annotation duration and frame count, and keeps a frame when its midpoint is in a selected interval. The released CSTA folds have equal test set sizes and each video appears once, so their mean equals the mean of all video scores for the fixed SceneSift method. CSTA's published results average training runs and use its reported checkpoint selection. SceneSift's cues were previously developed on these benchmarks. Model outputs from the cited papers were not regenerated.

Per-video results are in [TVSum CSV](tvsum.csv) and [SumMe CSV](summe.csv). Reproduce from the repository root using the manifests created by the dataset converters. The SumMe run requires `h5py` and the `eccv16_dataset_summe_google_pool5.h5` member of the benchmark archive.

```bash
python -m experiments.compare_protocols tvsum experiments/tvsum/manifest.csv /path/to/data/ydata-tvsum50-anno.tsv /tmp/protocol-tvsum.csv
python -m experiments.compare_protocols summe experiments/summe/manifest.csv /path/to/SumMe/GT /tmp/protocol-summe.csv --csta-summe-h5 /path/to/eccv16_dataset_summe_google_pool5.h5
```

Reference SHA-256 values:

- SumMe HDF5: `db3816d2504f322c1107fd5e4d8d612380b1f3ca9cb1e5ce06a113f6515ab278`
- TVSum TSV: `13972d16f2f05016dcbb4a62563cc74db98e829facbd8151cd0276cf47b4bd98`
