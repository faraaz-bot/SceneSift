# Classical CV benchmark results

On 10 December 2026, SceneSift evaluated all 25 SumMe and 50 TVSum videos with its fixed classical configuration and a 15% summary budget. The evaluator averages annotators within each video and then averages videos equally within each dataset.

| Dataset | Videos | Rater records | Mean temporal F1 | Kendall τ-b | Spearman ρ |
| --- | ---: | ---: | ---: | ---: | ---: |
| SumMe | 25 | 390 | 0.185 | 0.076 | 0.095 |
| TVSum | 50 | 1,000 | 0.185 | 0.093 | 0.121 |

The [aggregate CSV](published/classical_current.csv) preserves the unrounded means. The [SumMe results](published/2026-12-10/summe/results.csv) and [TVSum results](published/2026-12-10/tvsum/results.csv) include every video. See the [TVSum category breakdown](published/2026-12-10/tvsum/summary.md), [SumMe run manifest](published/2026-12-10/summe/run.json), [TVSum run manifest](published/2026-12-10/tvsum/run.json), and [archive and source checksums](published/2026-12-10/provenance.json) for verification. The two runs overlapped, so their recorded wall times describe these runs only.

SumMe supplies human-selected intervals. TVSum supplies importance ratings, which SceneSift converts to reference intervals for F1 using a documented tie rule. Both runs use the midpoint of the available footage for the partial final bin. SumMe informed the cue design and TVSum was inspected during earlier development, so both are previously seen benchmarks. The [November aggregates](published/classical_historical.csv) remain available as a historical record.

## How to read the metrics

Kendall τ-b and Spearman ρ ask whether SceneSift and human annotators put the same moments higher in the ranking. If a human rates a bike trick above the rider's setup, does SceneSift give the trick a higher score too? Kendall compares pairs of moments and accounts for ties. Spearman compares the overall rankings and reflects how far apart the rank positions are.

For both metrics, **+1** means perfect agreement, **0** means no rank association, and **−1** means the rankings run in opposite directions. A Spearman score of **0.120** is a correlation on that scale. **Temporal F1** answers a different question: how much time overlaps between SceneSift's reel and the reference summary, relative to the lengths of both.

## Comparison using the papers' evaluation rules

| Dataset and evaluation | Method | Kendall τ-b | Spearman ρ |
| --- | --- | ---: | ---: |
| TVSum, Otani et al. | SceneSift | 0.092 | 0.120 |
| TVSum, Otani et al. | dppLSTM, published | 0.042 | 0.055 |
| TVSum, Otani et al. | DR-DSN, published | 0.020 | 0.026 |
| TVSum, CSTA | SceneSift | 0.093 | 0.120 |
| TVSum, CSTA | CSTA, published | 0.194 | 0.255 |
| SumMe, CSTA | SceneSift | 0.074 | 0.083 |
| SumMe, CSTA | CSTA, published | 0.246 | 0.274 |

Otani et al. score TVSum at every annotated frame. CSTA samples every 15th frame for TVSum and compares binary summary selections with the mean preprocessed human masks for SumMe. The table applies each rule to SceneSift's predictions and compares the result with the corresponding published rows. The model training and development histories differ, and the other methods' predictions were not regenerated here. [Otani et al., Table 2](https://openaccess.thecvf.com/content_CVPR_2019/papers/Otani_Rethinking_the_Evaluation_of_Video_Summaries_CVPR_2019_paper.pdf#page=7) · [Son et al., Table 1](https://arxiv.org/html/2405.11905v1)

## What the scores show

- **TVSum, every frame.** SceneSift scores higher than the published dppLSTM and DR-DSN results on both metrics. The scores are still close to zero, so the agreement with human rankings is weak.
- **TVSum, every 15th frame.** SceneSift scores almost the same as it did using every frame. CSTA scores higher on both metrics under this rule, indicating closer agreement with human rankings.
- **SumMe, finished reel.** Each frame is marked as kept or skipped. The evaluator asks whether the frames kept by the system are also the ones more annotators kept. CSTA scores higher on both metrics under this rule. Comparing SceneSift's SumMe and TVSum scores directly mixes two changes: the videos and what the evaluator measures.

The classical cues capture some of what people find interesting. The tables describe numerical gaps. Identifying which design choices explain CSTA's lead would require a controlled experiment, and testing the gaps for statistical significance would require the other systems' matched per-video scores.

See [protocol details and per-video results](published/protocol-comparison/README.md), and the [report](../research/SceneSift_report.pdf) for the methods behind each system.

## Controls and sampling limits

Diagnostic controls matched each reel's total duration. Evenly spaced clips also matched its clip count. A second control circularly shifted the same intervals 64 times using random seed 843.

| Dataset | SceneSift F1 | Evenly spaced | Mean circular shift |
| --- | ---: | ---: | ---: |
| SumMe | 0.185 | 0.140 | 0.141 |
| TVSum | 0.185 | 0.154 | 0.147 |

Paired bootstrap intervals for the gain over evenly spaced clips were [-0.004, 0.093] on SumMe and [0.008, 0.056] on TVSum, using 20,000 resamples and seed 843. These controls were chosen after the main analysis. The SumMe result remains uncertain. Per-video measurements are in [SumMe controls](published/controls/summe.csv) and [TVSum controls](published/controls/tvsum.csv). Reproduce with `python -m experiments.control_baselines summe` or `tvsum` after preparing the dataset manifests.

Residual motion and moving area had median within-video Spearman correlation 0.967 across eight systematically spaced TVSum videos (range 0.888–0.988). The cues are related, so equal weighting can emphasize the same motion evidence. An ablation is needed to measure each cue's incremental value. Four-frame-per-second sampling also missed a synthetic 125 ms event entirely between sample times. These are limitations of the evaluated fixed design.
