"""Local demonstration of the single classical CV method; python app.py."""
from __future__ import annotations
import argparse
import csv
import inspect
import tempfile
import shutil
from pathlib import Path
import gradio as gr
from scenesift.pipeline import summarize

ROOT = Path(__file__).resolve().parent
CSS = ".gradio-container { max-width: 1000px !important; margin: auto !important; }"
STYLE = {"css": CSS, "theme": gr.themes.Soft()}
STYLE_ON_BLOCKS = "css" in inspect.signature(gr.Blocks.__init__).parameters
IDLE = "Upload a video to inspect the classical cues and render a highlight reel."


def analyse(path, seconds, progress=gr.Progress(), out=None):
    if not path:
        return "Upload a video first.", None, [], None
    try:
        out = Path(out) if out else Path(tempfile.mkdtemp(prefix="scenesift-classical-"))
        summary = summarize(path, target_seconds=float(seconds), out_dir=out,
                            progress=lambda f,m: progress(f,desc=m))
        rows = [[i+1, f'{c["start"]:.2f}', f'{c["end"]:.2f}', f'{c["score"]:.3f}',
                 c["rationale"], ", ".join(f"{k}: {v:.3f}" for k,v in c["evidence"].items())]
                for i,c in enumerate(summary.clips)]
        missing = ", ".join(summary.evidence_missing)
        note = f" Missing cues: {missing}." if missing else ""
        return summary.describe()+note, summary.output_path, rows, summary.json_path
    except (ValueError, OSError, RuntimeError) as exc:
        return f"Could not process the video: {exc}", None, [], None


def cleanup_output(directory):
    if directory:
        path = Path(directory)
        if path.name.startswith("scenesift-classical-"):
            shutil.rmtree(path, ignore_errors=True)


def analyse_session(path, seconds, directory, progress=gr.Progress()):
    cleanup_output(directory)
    directory = tempfile.mkdtemp(prefix="scenesift-classical-")
    result = analyse(path, seconds, progress, directory)
    if result[1] is None:
        cleanup_output(directory)
        directory = None
    return (*result, directory)


def clear_session(directory):
    cleanup_output(directory)
    return None, 60, IDLE, None, [], None, None


def benchmark_results():
    with open(ROOT/"experiments/published/classical_current.csv", newline="", encoding="utf-8") as handle:
        return [[row["dataset"], int(row["videos"]), *(f"{float(row[key]):.3f}" for key in
                ("f1", "kendall_tau", "spearman_rho"))] for row in csv.DictReader(handle)]


with gr.Blocks(title="SceneSift | Classical computer vision", delete_cache=(3600, 86400),
               **(STYLE if STYLE_ON_BLOCKS else {})) as demo:
    gr.Markdown("# SceneSift: Classical computer vision for video highlights\n"
                "One method using SIFT matching, RANSAC homographies, image subtraction, moving-area "
                "thresholding, Canny edges and HSV colour descriptors. No model download or training is required.")
    gr.Markdown("### How clips are scored\n"
                "**Scene motion:** subtract aligned images. **Moving area:** threshold the smoothed difference. "
                "**Camera motion:** measure the homography's corner displacement. **Edges:** measure Canny edge density. "
                "**Colour:** compare HSV and coarse-layout descriptors with the video's appearance and recent history.\n\n"
                "Cues are normalized within this video and equally weighted over available cues. "
                "Scores measure relative visual evidence, not event understanding or accuracy.")
    video = gr.Video(label="Source video", sources=["upload"], format=None)
    seconds = gr.Slider(1, 180, value=60, step=1, label="Summary duration (seconds)")
    with gr.Row():
        button = gr.Button("Create highlights", variant="primary")
        clear = gr.Button("Clear")
    status = gr.Markdown(IDLE)
    reel = gr.Video(label="Classical CV highlight reel", interactive=False)
    clips = gr.Dataframe(headers=["Clip", "Start", "End", "Score", "Evidence", "Weighted contributions"], interactive=False)
    report = gr.File(label="Timestamps, cues, settings and measured times (JSON)", interactive=False)
    directory = gr.State(None, time_to_live=86400, delete_callback=cleanup_output)
    button.click(analyse_session, inputs=[video, seconds, directory],
                 outputs=[status, reel, clips, report, directory])
    clear.click(clear_session, inputs=[directory],
                outputs=[video, seconds, status, reel, clips, report, directory])
    gr.Markdown("### Benchmark results\n"
                "Average agreement with human annotations on the full SumMe and TVSum datasets, "
                "using a summary budget of 15% of each video.")
    gr.Dataframe(headers=["Dataset", "Videos", "F1", "Kendall tau", "Spearman rho"],
                 value=benchmark_results(), interactive=False)
    if (ROOT/"research/SceneSift_report.pdf").is_file():
        gr.File(value=str(ROOT/"research/SceneSift_report.pdf"), label="Research report", interactive=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    demo.launch(server_name=args.host, server_port=args.port, share=args.share,
                **({} if STYLE_ON_BLOCKS else STYLE))

if __name__ == "__main__":
    main()
