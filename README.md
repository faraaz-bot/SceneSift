# SceneSift

Video highlight extraction using classical computer vision: SIFT feature matching, RANSAC homographies, image warping/subtraction, Gaussian smoothing and thresholding, camera displacement, Canny edges, and HSV colour/layout descriptors. There is one fixed-weight method, with no neural models, model downloads, supervised fitting, speech analysis, or text requests. Audio is preserved only for playback.

## Run

Requires Python 3.10 or newer. FFmpeg comes from PATH or the binary bundled by imageio-ffmpeg.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
python -m scenesift summarize video.mp4 --duration 60 --out output
python -m unittest discover -s tests -v
```

The app defaults to localhost. `--host 0.0.0.0` enables network access and `--share` creates a public Gradio link; choose these explicitly when appropriate.

## Report and results

The [research report](research/SceneSift_report.pdf) explains how SceneSift measures motion, structure, and appearance. It compares those techniques and the full SumMe and TVSum runs with published work on dppLSTM, DR-DSN, and CSTA. See the [report build instructions](research/README.md) for local PDF builds and Overleaf.

The [benchmark results](experiments/RESULTS.md) explain what Kendall, Spearman, and temporal F1 measure, and how to interpret the comparisons with dppLSTM, DR-DSN, and CSTA. They also link to per-video scores and input checksums for all 75 videos at a 15% summary budget.

## Evaluation

```bash
python experiments/convert_summe.py path/to/SumMe --out experiments/summe
python -m scenesift evaluate experiments/summe/manifest.csv --budgets 15% --config configs/default.yaml --out experiments/results/summe
python experiments/convert_tvsum.py path/to/ydata-tvsum50-v1_1 --out experiments/tvsum
python -m scenesift evaluate experiments/tvsum/manifest.csv --budgets 15% --config configs/default.yaml --out experiments/results/tvsum
```

Each run writes per-video `results.csv`, separate summaries for each budget, and `run.json` with settings, software versions, input hashes and source revision. Timing measures fresh classical analysis plus scoring/selection; rendering and evaluation metrics are excluded. Inter-annotator agreement is a reference, not a ceiling. No accuracy claim follows from synthetic software tests.

See [methods](docs/METHODS.md), [datasets](docs/DATASETS.md), and [evaluation instructions](experiments/README.md).
