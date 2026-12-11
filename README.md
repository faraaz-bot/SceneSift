# SceneSift

Video highlight extraction using classical computer vision: SIFT feature matching, RANSAC homographies, image warping/subtraction, Gaussian smoothing and thresholding, camera displacement, Canny edges, and HSV colour/layout descriptors. There is one fixed-weight method, with no neural models, model downloads, supervised fitting, speech analysis, or text requests. Audio is preserved only for playback.

## Run the Gradio app

Requires Python 3.10 or newer. FFmpeg can be installed on your system and added to `PATH`; otherwise the app can use the binary bundled by `imageio-ffmpeg`.

Check `python3 --version` before creating the virtual environment. On macOS, the system `python3` may still be Python 3.9. If it is older than 3.10, install a supported Python release and use its versioned command (for example, `python3.12`) instead of `python3` below. If `.venv` already exists, check `.venv/bin/python --version` too; an environment created with an older Python must be recreated with the supported interpreter.

From the repository root, create and activate a virtual environment, then install the requirements:

```bash
python3 -m venv .venv
source .venv/bin/activate       # macOS/Linux
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Start the web app:

```bash
python app.py
```

Open <http://127.0.0.1:7860> in your browser. Upload a video, set the desired summary duration, and select **Create highlights**. The page shows the rendered reel, selected clip timestamps and cue evidence, and a downloadable JSON report. **Clear** removes the current generated session files. The research PDF and benchmark results are also shown in the app.

To choose a different local port, use `python app.py --port 7861`. By default, the app listens on this computer only. `python app.py --host 0.0.0.0` exposes it on the local network, and `python app.py --share` creates a public Gradio link; use those options only when you intend to make the app reachable by others.

The web interface is optional. To process a video from the command line instead, run:

```bash
python -m scenesift summarize video.mp4 --duration 60 --out output
```

To run the repository's test suite:

```bash
python -m unittest discover -s tests -v
```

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
