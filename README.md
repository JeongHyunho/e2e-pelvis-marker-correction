# e2e-pelvis-marker-correction

Soft-tissue artifact correction of alternative pelvis markers, trained end to end through differentiable inverse
kinematics and inverse dynamics. Code, trained weights and test data for

H. Jeong and K. Kong, "Learning Soft-Tissue Artifact Correction of Alternative Pelvis Markers Through End-to-end
Differentiable Inverse Kinematics and Dynamics," submitted to IEEE Trans. Neural Syst. Rehabil. Eng.

## Install

```bash
git clone https://github.com/JeongHyunho/e2e-pelvis-marker-correction.git
cd e2e-pelvis-marker-correction
pip install -e .
```

Requires Python 3.10+ and PyTorch 2.5+. The results below were obtained with Python 3.11, PyTorch 2.5.1 and
CUDA 12.1.

## Test results

Download `data.zip` and `weights.zip` from the release, unzip both in the repository root, and run

```bash
python -m e2e_pelvis.evaluate --data data --weights weights
```

```text
Phase-max RMSE, mean +/- SD over 13 trials (left and right averaged)
                                     no-landmark         corrected  reduction
hip flexion angle (deg)            3.78 +/- 1.10     1.35 +/- 0.52       63 %
hip adduction angle (deg)          3.51 +/- 0.59     0.89 +/- 0.27       74 %
hip rotation angle (deg)           4.12 +/- 1.07     0.90 +/- 0.21       77 %
knee angle (deg)                   1.78 +/- 0.53     0.61 +/- 0.19       65 %
ankle angle (deg)                  1.03 +/- 0.24     0.32 +/- 0.09       67 %
hip flexion moment (N m/kg)      0.065 +/- 0.016   0.018 +/- 0.008       71 %
hip adduction moment (N m/kg)    0.046 +/- 0.010   0.011 +/- 0.003       76 %
hip rotation moment (N m/kg)     0.013 +/- 0.004   0.003 +/- 0.002       73 %
```

Per-trial values are written to `results/`. On other hardware or with `--device cpu` the last digits may differ.

## Training

```bash
python -m e2e_pelvis.train --config configs/residual_knee.yaml --train <dir> --val <dir> --out <dir>
```

Trial folders follow `data/README.md`. `configs/` also holds the settings of the ablation variants. The training
and validation trials, and the preprocessing of raw recordings into IK results and input features, are not
included.

## Tests

```bash
pip install -e ".[test]"
pytest
```

## License

Code: MIT. Data: CC BY 4.0. The OpenSim models in the data are scaled from Gait2354 (CC BY 3.0).
