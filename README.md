# Phase 2 — Reproduction of Srivaishnavi et al. (IJST 2025, 18(17):1309–1320)

Brain tumour MRI classification (glioma / meningioma / no tumour / pituitary) using **traditional image processing and classical ML only**. No CNNs or deep learning.

`phase2_reproduction.ipynb` runs the whole pipeline end to end. It was executed top to bottom, so all outputs (tables, figures, metrics) are saved inside it and can be read without rerunning.

## What the notebook does
1. **MACB segmentation**: 3×3 Gaussian → CLAHE → morphological closing/erosion → circular contour at the cluster centroid → Chan–Vese → Boltzmann Monte Carlo refinement (T0 = 100, ρ = 0.95, stop at 0.01).
2. **31 features**: shape (4), GLCM (4), wavelet (16), LBP (3), intensity (4), after Gaussian → resize 227×227 → min-max.
3. **31 feature combinations × 8 classifiers** (SVM, LR, LDA, DT, RF, AdaBoost, KNN, NB) with MATLAB-like default settings, trained on `Training/` and tested on `Testing/`.
4. **Comparison** with the paper's Table 3 and its best configuration (5 families + DT), plus a diagnostic run on unsegmented images.

## How to run
```bash
pip install numpy pandas scipy scikit-image scikit-learn opencv-python PyWavelets matplotlib joblib jupyter
```
1. Download the Kaggle *Brain Tumor MRI Dataset* (Masoud Nickparvar) so that you have `data/Training/<class>/` and `data/Testing/<class>/`.
2. In the first code cell, set `DATA_DIR` to that folder.
3. Run All. A first run takes about 30–40 min on 2 cores. Features and results are cached in `outputs/`, so reruns take a few minutes (set `FORCE_RECOMPUTE = True` to redo everything).

Seeds are fixed, so a rerun gives the same numbers.

## Key results (test set, 1,600 images)
| | Paper | Ours |
|---|---|---|
| 5 families + Decision Tree (paper's best) | 96.05% | 58.38% |
| Best of the 248 runs | 96.05% (DT) | 76.44% (RF) |
| Same features on unsegmented images, DT / RF | – | 80.56% / 88.69% |

Also, the paper's own Fig. 3 confusion matrix implies 93.44%, not the reported 96.05%.

## Notes
- **Dataset version:** we used the newer 7,200-image release (5,600 train / 1,600 test). The paper used the 7,023-image release (5,712 / 1,311).
- **Assumptions:** settings the paper does not report (CLAHE clip, structuring elements, cluster selection, Chan–Vese iterations, snake weights, wavelet type, GLCM levels, LBP summary, classifier settings) are marked `ASSUMPTION` in the code.
- **No segmentation score:** this dataset has no ground-truth masks, so segmentation accuracy (Dice) cannot be measured here.
