"""python -m scenesift summarize|evaluate: classical CV only."""
from __future__ import annotations
import argparse
import sys
from .config import Config


def main(argv=None):
    parser = argparse.ArgumentParser(prog="scenesift", description="Classical CV video highlight extraction.")
    commands = parser.add_subparsers(dest="command", required=True)
    summary = commands.add_parser("summarize", help="Create a classical-CV highlight reel.")
    summary.add_argument("video")
    summary.add_argument("--duration", type=float, default=60.0)
    summary.add_argument("--out", default="output")
    summary.add_argument("--config")
    summary.add_argument("--no-render", action="store_true")
    evaluate = commands.add_parser("evaluate", help="Evaluate classical CV on human annotations.")
    evaluate.add_argument("manifest")
    evaluate.add_argument("--out", default="experiments/results")
    evaluate.add_argument("--budgets", nargs="+", default=["15%"])
    evaluate.add_argument("--split", default="test")
    evaluate.add_argument("--config")
    args = parser.parse_args(argv)
    try:
        cfg = Config.from_file(args.config) if args.config else Config()
        if args.command == "summarize":
            from .pipeline import summarize
            result = summarize(args.video, target_seconds=args.duration, cfg=cfg,
                               out_dir=args.out, render=not args.no_render)
            print(result.describe())
            print(f"Details: {result.json_path}")
        else:
            from .evaluation import run_evaluation
            run_evaluation(args.manifest, args.out, cfg=cfg, budgets=tuple(args.budgets), split=args.split)
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    sys.exit(main())
