# Data and literature comparison

SumMe has 25 user videos with human-selected summaries. Extract the [official SumMe archive](https://data.vision.ee.ethz.ch/cvl/SumMe/SumMe.zip) and pass the directory containing `GT/` and `videos/` to `convert_summe.py`. The MATLAB labels supply frame counts, duration, and each annotator's selections. The converter accepts the original WebM files. The release is for noncommercial research use.

TVSum has 50 videos, 20 annotators per video, and ratings per two-second interval. Extract the [official TVSum 1.1 archive](https://people.csail.mit.edu/yalesong/tvsum/tvsum50_ver_1_1.tgz), then extract the enclosed `ydata-tvsum50-data.zip` and `ydata-tvsum50-video.zip` into the same directory. Pass the directory containing `data/ydata-tvsum50-anno.tsv` and `video/*.mp4` to `convert_tvsum.py`. It preserves ratings for correlation and constructs a 15% reference summary by sorting ratings, breaking ties by neighbouring ratings and then time. F1 depends on that tie rule. The [dataset authors](https://github.com/yalesong/tvsum) identify the source videos as CC BY 3.0.

The repository keeps the resulting measurements and input checksums. Download both archives to reproduce the runs. The single method uses fixed equal cue weights. SumMe informed cue selection, and TVSum was inspected before the classical design changed. Treat both as previously seen benchmarks.

## Published results

The [TVSum comparison](../experiments/RESULTS.md) draws dppLSTM and DR-DSN correlations from Otani et al., Table 2, and CSTA correlations from Son et al., Table 1. The [source CSV](../experiments/published/literature_tvsum.csv) records the provenance of each row.

The [protocol comparison](../experiments/published/protocol-comparison/README.md) applies the papers' rank correlation rules to SceneSift's predictions on the corresponding frame grids. It uses the preprocessed human masks for CSTA's SumMe evaluation. The training and development histories still differ. A paired statistical comparison would require the cited methods' per-video results.

Inter-annotator agreement is a descriptive reference, not a ceiling. Match time grids, annotation conversion and duration budgets before interpreting a numerical gap.
