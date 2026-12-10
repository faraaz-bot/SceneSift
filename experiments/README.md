# Reproducing the classical evaluation

Only the classical CV approach is implemented. External methods are attributed in `published/literature_tvsum.csv`; there is no local alternative-method comparison runner.

## Data

Download and unpack the archives as described in [the dataset instructions](../docs/DATASETS.md). Run `python experiments/convert_summe.py path/to/SumMe --out experiments/summe` or `python experiments/convert_tvsum.py path/to/ydata-tvsum50-v1_1 --out experiments/tvsum`. A full run should convert 25 SumMe videos and 50 TVSum videos. No raw videos are committed.

A manifest lists `source_id,category,path,annotation,split`; relative paths resolve from the manifest directory. IDs must be unique in a split and match annotation video IDs. An annotation contains `video_id`, `category`, and `annotators` mapping names to source-relative [start,end) intervals. Optional `importance` holds `step_seconds` and per-annotator score arrays, with matching annotators and time grids. This method accepts no text requests.

## Run

```bash
python -m scenesift evaluate experiments/summe/manifest.csv --budgets 15% --config configs/default.yaml --out experiments/results/summe
python -m scenesift evaluate experiments/tvsum/manifest.csv --budgets 15% --config configs/default.yaml --out experiments/results/tvsum
```

`--budgets 30 60 15%` also works. Each budget stays distinct in the report; budgets covering the full source are skipped. `--split` selects the manifest split. Every run performs fresh uncached analysis for meaningful runtime measurement.

Output: `results.csv` (each video/budget), `summary.md` (each category/budget), and `run.json` (config, Python/dependency versions, commit and dirty status, input and annotation hashes). Save these with any reported table. Generated output is ignored by default; reviewed numerical artifacts can be committed explicitly without videos or private annotations.

F1 is temporal overlap averaged across annotators. Kendall tau-b and Spearman rho correlate the continuous candidate score curve with each annotator's scores. A partial final bin uses only the available video for its midpoint and the SumMe annotator's selected share. Event coverage is the fraction of annotated intervals at least half covered. Human pairwise agreement provides a reference. Runtime includes metadata, decoding, all classical measurements, scoring and selection. It excludes rendering, metrics, and provenance hashing.

See [the benchmark results](RESULTS.md) for the full rerun and the archived historical aggregates.
