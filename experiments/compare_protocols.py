"""Evaluate fixed SceneSift predictions using the papers' rank correlation protocols."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
from scipy.io import loadmat
from scipy.stats import kendalltau, spearmanr

from scenesift.config import Config
from scenesift.evaluation import read_manifest
from scenesift.pipeline import analyze, score, summarize


def frame_importance(scored, times):
    """Project overlapping clip scores onto frame timestamps, using the main evaluator's floor."""
    total = np.zeros(len(times))
    count = np.zeros(len(times), dtype=int)
    for segment, value in zip(scored.segments, scored.score):
        start, end = np.searchsorted(times, [segment.start, segment.end])
        total[start:end] += value
        count[start:end] += 1
    return np.where(count > 0, total / np.maximum(count, 1), min(scored.score))


def correlations(prediction, references):
    pairs = [(kendalltau(prediction, ref).statistic, spearmanr(prediction, ref).statistic)
             for ref in references]
    if not np.isfinite(pairs).all():
        raise ValueError('Rank correlation is undefined for a constant prediction or reference.')
    return tuple(map(fmean, zip(*pairs)))


def read_tvsum(path):
    labels = defaultdict(list)
    with path.open(newline='', encoding='utf-8') as handle:
        for video_id, _, scores in csv.reader(handle, delimiter='\t'):
            labels[video_id].append(np.asarray(scores.split(','), dtype=float))
    return {video_id: np.stack(rows) for video_id, rows in labels.items()}


def read_csta_summe(path):
    import h5py

    with h5py.File(path) as handle:
        return {video['video_name'][()].decode('utf-8'): video['user_summary'][:]
                for video in handle.values()}


def compare(dataset, manifest, labels, output, csta_annotations=None, csta_summe=None):
    cfg = Config(use_cache=False)
    tvsum = read_tvsum(labels) if dataset == 'tvsum' else None
    csta_tvsum = read_tvsum(csta_annotations) if csta_annotations else tvsum
    summe_masks = read_csta_summe(csta_summe) if dataset == 'summe' else None
    rows = []
    sources = read_manifest(manifest)
    expected = 50 if dataset == 'tvsum' else 25
    if len(sources) != expected or len({source['source_id'] for source in sources}) != expected:
        raise ValueError(f'Expected {expected} distinct {dataset} videos.')
    for source in sources:
        video_id, video = source['source_id'], source['path']
        print(f'{dataset}: {video_id}', flush=True)
        analysis = analyze(video, cfg)
        scored = score(analysis, cfg)
        if dataset == 'tvsum':
            references = tvsum[video_id]
            csta_references = csta_tvsum[video_id]
            if csta_references.shape != references.shape or references.shape[0] != 20:
                raise ValueError(f'Unexpected reference shape for {video_id}.')
            times = np.arange(references.shape[1]) / analysis.info['fps']
            prediction = frame_importance(scored, times)
            comparisons = [('otani_tvsum_frame', prediction, references),
                           ('csta_tvsum_stride15', prediction[::15], csta_references[:, ::15])]
        else:
            annotation = loadmat(labels / (Path(video).stem + '.mat'), simplify_cells=True)
            references = summe_masks[Path(video).stem]
            if references.shape != np.asarray(annotation['user_score']).T.shape:
                raise ValueError(f'Unexpected reference shape for {video_id}.')
            times = np.arange(references.shape[1]) * float(annotation['video_duration']) / references.shape[1]
            # Sample each frame at its centre to keep rasterization within one frame of the reel budget.
            times += float(annotation['video_duration']) / (2 * len(times))
            reel = summarize(video, target_seconds=0.15 * analysis.duration, cfg=cfg,
                             analysis=analysis, scored=scored)
            selected = np.zeros(len(times), dtype=bool)
            for start, end in reel.intervals():
                selected |= (times >= start) & (times < end)
            comparisons = [('csta_summe_binary', selected, [references.mean(axis=0)])]
        for protocol, prediction, references in comparisons:
            tau, rho = correlations(prediction, references)
            rows.append(dict(video_id=video_id, protocol=protocol, samples=len(prediction),
                             kendall_tau_b=tau, spearman_rho=rho))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for protocol in dict.fromkeys(row['protocol'] for row in rows):
        subset = [row for row in rows if row['protocol'] == protocol]
        print(protocol, len(subset), fmean(row['kendall_tau_b'] for row in subset),
              fmean(row['spearman_rho'] for row in subset))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=('summe', 'tvsum'))
    parser.add_argument('manifest', type=Path)
    parser.add_argument('labels', type=Path, help='Original SumMe GT directory or TVSum annotation TSV.')
    parser.add_argument('output', type=Path)
    parser.add_argument('--csta-annotations', type=Path, help='CSTA TVSum TSV when available.')
    parser.add_argument('--csta-summe-h5', type=Path, help='The eccv16 SumMe HDF5 masks used by CSTA.')
    args = parser.parse_args()
    if args.dataset == 'summe' and not args.csta_summe_h5:
        parser.error('--csta-summe-h5 is required for the CSTA SumMe protocol')
    compare(args.dataset, args.manifest, args.labels, args.output, args.csta_annotations, args.csta_summe_h5)


if __name__ == '__main__':
    main()
