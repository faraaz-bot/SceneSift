# The classical CV method

SceneSift implements one method. The full explanation and equations are in [the report](../research/main.tex).

1. Decode presentation timestamps relative to the first video frame; sample 4 frames/s. Average FPS is never used as a timestamp clock. Reduce grayscale frames to width 160.
2. Match SIFT descriptors with the 0.75 nearest/second-nearest distance ratio test. Estimate a homography by RANSAC, with a 3-pixel reprojection threshold and at least 8 inliers. Reject warps covering less than half the frame. A dominant moving foreground and parallax can violate the background-motion assumption.
3. Measure mean aligned absolute difference (scene motion), the fraction of smoothed aligned differences above 20 gray levels (moving area), and mean corner displacement under the homography (camera motion). Failed alignment falls back to unaligned subtraction, with camera displacement unknown.
4. Measure Canny edge density at thresholds 50/150. Gaussian 5x5 smoothing is explicit in the moving-area branch, not the Canny branch.
5. At 1 frame/s, combine an 8x4x4 HSV histogram with a 6x6 grayscale thumbnail. Compute candidate dissimilarity to the video mean and the preceding minute; normalize each component before combining.
6. Detect cuts by grayscale histogram changes above max(0.4, median + 8*MAD scale). Mask motion samples spanning cuts. Build 2–12-second shots plus 4/8-second windows at 50% overlap. Snap within 0.75 seconds of cuts. Drop mostly blank candidates, retaining them if the entire video would be removed.
7. Normalize each cue by median/MAD and a logistic transform. This puts its median, not necessarily mean, at 0.5. Constant cues are neutral. Equally weight available cues; candidates missing an otherwise available cue receive 0.5 for it. There is no fitted fusion.
8. Rank candidates and count the union of context-padded spans against the budget. Clamp context to source bounds, merge overlaps, trim the last clip if necessary, and render chronologically. Keep source audio with its relative start offset; audio is not scored.

Feature values are relative visual measurements, not probabilities of meaningful events. Temporal F1 measures agreement rather than classification accuracy. No category routing, semantic analysis, alternate summarizer, or learned diversity constraint exists.

Code: `features/classical.py`, `frames.py`, `media.py`, `segmentation.py`, `scoring.py`, `selection.py`, `pipeline.py`, `export.py`; evaluation: `evaluation.py`.

Source validation decodes the complete video stream and rejects broken files. Export selects the default audio track, renders at 30 frames per second, and verifies decoded output duration within one output frame. Whole-source returns are labeled explicitly. The UI deletes its original generated files on replacement, Clear, and session expiry. Gradio's delivery cache expires separately after 24 hours.
