from collections import defaultdict
import csv
from dataclasses import replace
import math
from pathlib import Path
from statistics import fmean
import sys
import numpy as np
from scenesift.config import Config
from scenesift.datatypes import Segment
from scenesift.evaluation import read_manifest, load_annotation, evaluate_intervals, reference_scores, rank_correlation
from scenesift.pipeline import analyze, score, summarize, importance_curve
from scenesift.selection import select

name=sys.argv[1]
root=Path('experiments')
manifest=read_manifest(root/name/'manifest.csv')
assert len(manifest)==(25 if name=='summe' else 50)
config=replace(Config.from_file('configs/default.yaml'), use_cache=False)
with (root/'published/2026-12-10'/name/'results.csv').open() as handle:
    prior={row['source_id']:row for row in csv.DictReader(handle)}
control=np.random.default_rng(843)
rows=[]
for row in manifest:
    key=row['source_id']
    ann=load_annotation(row['annotation']); a=analyze(row['path'],config); s=score(a,config)
    budget=a.duration*.15
    reel=summarize(row['path'], target_seconds=budget,cfg=config,analysis=a,scored=s)
    actual=evaluate_intervals(reel.intervals(),ann)['f1']
    step, refs=reference_scores(ann,a.duration)
    tau=rank_correlation(importance_curve(s,a.duration,step,len(next(iter(refs.values())))),refs)['kendall_tau']
    count=len(reel.clips); spacing=a.duration/count; width=reel.total_seconds/count
    uniform=[(i*spacing+(spacing-width)/2,i*spacing+(spacing+width)/2) for i in range(count)]
    uniform_value=evaluate_intervals(uniform,ann)['f1']
    shifts=[]
    for shift in control.uniform(0,a.duration,64):
        spans=[]
        for start,end in reel.intervals():
            x=(start+shift)%a.duration; y=x+end-start
            spans.append((x,min(y,a.duration)))
            if y>a.duration: spans.append((0,y-a.duration))
        shifts.append(evaluate_intervals(spans,ann)['f1'])
    rows.append({'source_id':key,'n_clips':count,'duration':a.duration,'summary_seconds':reel.total_seconds,
                 'f1':actual,'prior_f1':float(prior[key]['f1']),'tau':tau,'prior_tau':float(prior[key]['kendall_tau']),
                 'uniform_f1':uniform_value,'mean_shifted_f1':fmean(shifts)})
    print(name,key,round(actual,3),round(uniform_value,3),flush=True)
out=root/'results'/f'{name}-controls.csv'
out.parent.mkdir(parents=True, exist_ok=True)
with out.open('w',newline='') as handle:
    writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
for metric in ('f1','uniform_f1','mean_shifted_f1','tau'):
    print(name,metric,fmean(r[metric] for r in rows),flush=True)
for metric in ('f1','tau'):
    print(name,'max absolute rerun delta',metric,max(abs(r[metric]-r['prior_'+metric]) for r in rows),flush=True)
