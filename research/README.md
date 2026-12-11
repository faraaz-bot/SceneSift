# Interpretable Video Highlight Extraction: Evaluating Classical Motion and Appearance Cues Against Human Judgments

Mohammed Faraaz Mustafa, Nadif Rahman, and Iliyan Ali. [Read the report PDF](SceneSift_report.pdf).

Upload `main.tex`, `references.bib`, `figures.tex`, and `results_figures.tex` to Overleaf. Select `main.tex` and pdfLaTeX. The figures are native TikZ; no external images or fonts are required.

Locally: `pdflatex main.tex`, `bibtex main`, then `pdflatex main.tex` twice. Alternatively run `tectonic main.tex`.

The report explains SIFT, descriptor matching and the ratio test, RANSAC, homographies, image warping and subtraction, Gaussian smoothing, moving-area thresholding, camera displacement, Canny, HSV histograms, normalization, and selection. It also explains the frame features, importance models, and training objectives behind dppLSTM, DR-DSN, and CSTA. Their TVSum scores come from the cited published evaluations.

The report uses the full SumMe and TVSum runs from 10 December 2026. Its figures include a schematic of homography alignment and image subtraction, protocol-matched rank-correlation comparisons, and duration-matched control results. The schematic is illustrative; the plots use measured repository outputs. The [results page](../experiments/RESULTS.md) links to the per-video tables and run provenance. The [November aggregates](../experiments/published/classical_historical.csv) are archived separately.
