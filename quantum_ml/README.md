# Study 3: Quantum Machine Learning for CT Slice Localization (simulation)

**Research question.** If quantum models (two quantum kernels and a variational quantum circuit) and classical models get exactly the same inputs, the same training rows and the same protocol, do the quantum models predict slice position better?

This is the third study in this project, after feature selection (Study 1, `ct_study.py`) and feature clustering
(Study 2, `feature_clustering_simple/`). It reuses their split, folds, preprocessing, clustering and metrics by
importing their code.

## Why quantum? Chemistry versus machine learning on classical data

Quantum computers are a natural fit for chemistry because molecules are themselves quantum systems, although even there the advantage is still debated. Most machine learning tasks, including this one, instead learn patterns from classical data, where proven quantum advantages are limited to specially constructed problems. The CT data is classical, so this study tests whether quantum models beat matched classical models on the same subsample and inputs. The full section, with references, is section 1 of [Report 4](Report4_Quantum_ML.pdf) ([Word version](Report4_Quantum_ML.docx)).

## Key results

- **No quantum advantage.** In cross-validation the classical RBF kernel (`rbf_krr`) has the lowest error of all models trained on the subsample (8.19 RMSE at PCA, d = 8). q_product is worse than it in 5 of 5 folds and q_iqp in 4 of 5.
- **On the test patients the two best subsample models are q_iqp (6.01) and rbf_krr (6.07).** The gap of 0.06 RMSE is the reverse of the cross-validation order and is far smaller than the fold-to-fold spread (CV SD 2.62), so it is a tie, not an advantage.
- **The variational circuit (vqr) is the weakest of the seven models.** On the test patients its RMSE is 9.86, against 8.86 for an MLP with about as many parameters, and it takes 48 s to train against 0.5 s.
- **Classical gradient boosting on all training rows is best overall** (hgb_full, test RMSE 5.60), but every model here is behind the earlier studies (5.24 with all 379 features, 4.63 with Study 2's 17 cluster averages): 8 inputs and a 20-slice-per-patient subsample cost accuracy.
- **Larger quantum neural networks beat the vqr but not their classical twin** (follow-up, cross-validation only). At PCA, d = 8 the hybrid network reaches 9.78 RMSE; the same network with a classical layer in place of the quantum layer reaches 8.96 and is better in 5 of 5 folds. Going up to 12 qubits does not close the gap.

Final evaluation on the 20 held-out test patients (10162 slices), each model at its CV-best setup:

| Model | Setup (CV-best) | CV RMSE | Test RMSE | Test MAE | Test R² | Fit (s) | Predict (s) | 95% coverage | Interval width |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| q_product | pca, d=8 | 8.58 ± 2.44 | 6.36 | 4.22 | 0.912 | 3.0 | 1.11 | 0.95 | 29.6 |
| q_iqp | pca, d=8 | 8.70 ± 2.62 | 6.01 | 3.87 | 0.922 | 7.1 | 4.96 | 0.97 | 34.9 |
| vqr | pca, d=8 | 11.41 ± 2.12 | 9.86 | 7.01 | 0.790 | 48.1 | 2.56 | – | – |
| rbf_krr | pca, d=8 | 8.19 ± 2.58 | 6.07 | 3.83 | 0.920 | 1.7 | 0.39 | 0.96 | 30.6 |
| mlp | pca, d=8 | 10.81 ± 1.65 | 8.86 | 5.73 | 0.830 | 0.5 | 0.00 | – | – |
| hgb_sub | pca, d=8 | 9.51 ± 2.67 | 6.86 | 4.13 | 0.898 | 0.2 | 0.02 | – | – |
| hgb_full | pca, d=8 | 8.37 ± 2.98 | 5.60 | 3.10 | 0.932 | 0.4 | 0.01 | – | – |

Reference lines (quoted, not recomputed): all 379 features + HGB = 5.24 (Study 1);
17 cluster averages + HGB = 4.63 (Study 2).

![Final test](figures/fig2_final_test.png)

## Matched-comparison design

- **Same split and folds as Studies 1 and 2.** 77 development patients (43275 slices) and 20 held-out test patients (10162 slices), checked against `results/environment_and_split.json`; the five patient-grouped CV folds from `ct_study.grouped_folds(g, 5, 42)`.
- **Everything is fitted on training patients only:** standardisation, PCA, the feature clustering, the ranking of the cluster averages, the angle map and all tuning.
- **Two input types, one input per qubit, d = 4, 6, 8 qubits.** `pca`: the first d principal components. `cluster`: Study 2's cluster averages (24 clusters, keep those with at least 5 members), ranked by |Spearman| with slice position, top d. Each input is mapped to an angle in [0, π] with the training 1st–99th percentiles (values outside are clipped). Every model gets these same angles.
- **One training subsample for every model:** 20 random slices per training patient (1200–1260 rows per fold, 1540 in the final fit). Only hgb_full uses all training rows, to show what the subsample costs.
- **Validation and test use all rows of the held-out patients.**
- **The test patients were used once,** for each model's CV-best (input, qubits) setup, after every choice was fixed.

| Model | What it is |
|---|---|
| `q_product` | quantum kernel, product embedding (no entanglement) |
| `q_iqp` | quantum kernel, IQP embedding (entangling) |
| `vqr` | variational quantum regressor (not tuned) |
| `rbf_krr` | classical RBF kernel (matched to the quantum kernels) |
| `mlp` | classical MLP (parameter count matched to the vqr; not tuned) |
| `hgb_sub` | gradient boosting on the same subsample |
| `hgb_full` | gradient boosting on all training rows |

- **Kernel models (q_product, q_iqp, rbf_krr)** are Gaussian processes: prior variance = var(y), noise = α·var(y), mean = mean(y) of the training rows. The posterior mean equals the kernel ridge prediction. Bandwidth γ (0.05, 0.1, 0.2, 0.5, 1 for the quantum kernels; 0.01, 0.03, 0.1, 0.3, 1 for RBF) and α (0.001, 0.01, 0.1, 1) are tuned by an inner 3-fold patient-grouped CV on the subsample.
- **Quantum kernel** k(x, x') = |⟨ψ(x)|ψ(x')⟩|², with the inputs scaled by γ. In simulation each statevector is computed once and the Gram matrix is |S_A* S_Bᵀ|². **Real hardware cannot do this:** it would need one circuit per pair of rows and a finite number of measurement shots per circuit, so every kernel value would carry sampling noise.
- **vqr:** 3 layers of [AngleEmbedding RY + StronglyEntanglingLayers] (data re-uploading), readout ⟨Z⟩ on qubit 0, then a trainable scale and bias; target scaled to [−1, 1]; Adam, learning rate 0.05, 30 epochs, batch 64. **Its hyperparameters are fixed, not tuned.**
- **mlp:** one hidden layer of 6 units (d = 4, 38 vqr parameters), 7 units (d = 6, 56 vqr parameters), 7 units (d = 8, 74 vqr parameters); not tuned.
- **hgb_sub / hgb_full:** Study 1's HistGradientBoosting (200 iterations, seed 42).
- **Simulator:** PennyLane `default.qubit`, exact and noise-free; seed 42 everywhere.

## Cross-validation (5 patient-grouped folds, RMSE mean ± SD; bold = the model's CV-best setup)

| Model | PCA d=4 | PCA d=6 | PCA d=8 | Cluster d=4 | Cluster d=6 | Cluster d=8 |
|---|---:|---:|---:|---:|---:|---:|
| q_product | 14.09 ± 3.42 | 9.95 ± 1.57 | **8.58 ± 2.44** | 15.86 ± 1.65 | 14.29 ± 1.77 | 11.63 ± 2.29 |
| q_iqp | 13.26 ± 2.13 | 9.48 ± 1.41 | **8.70 ± 2.62** | 15.87 ± 1.55 | 14.39 ± 1.53 | 11.72 ± 2.13 |
| vqr | 13.78 ± 1.54 | 11.70 ± 1.50 | **11.41 ± 2.12** | 17.30 ± 1.10 | 17.40 ± 2.17 | 15.34 ± 1.84 |
| rbf_krr | 13.14 ± 2.69 | 9.60 ± 1.76 | **8.19 ± 2.58** | 15.45 ± 1.63 | 13.71 ± 1.85 | 11.26 ± 2.27 |
| mlp | 14.51 ± 0.99 | 12.10 ± 1.45 | **10.81 ± 1.65** | 16.44 ± 1.03 | 14.96 ± 1.18 | 13.28 ± 1.97 |
| hgb_sub | 13.57 ± 2.35 | 10.88 ± 1.77 | **9.51 ± 2.67** | 15.70 ± 1.58 | 13.27 ± 1.61 | 10.19 ± 1.80 |
| hgb_full | 12.45 ± 2.79 | 9.50 ± 2.24 | **8.37 ± 2.98** | 14.12 ± 1.69 | 12.69 ± 2.16 | 9.99 ± 3.20 |

![CV RMSE vs qubits](figures/fig1_cv_rmse_vs_qubits.png)

## Follow-up: quantum neural networks (`qann/`, cross-validation only)

The vqr is a very small quantum neural network: it reads out one qubit and starts from random angles. This follow-up, done after the final test, checks whether a stronger design changes the conclusion. It uses the same folds, inputs, angles and training subsample, and **it was not scored on the test patients.**

- **qnn:** trainable input scaling, 3 data re-uploading layers as in the vqr, ⟨Z⟩ of every qubit, then a linear output (89 parameters at d = 8).
- **hybrid:** a classical dense layer, the same quantum layers, then a linear output (153 parameters).
- **twin:** the classical control. The hybrid network with its quantum layers replaced by a tanh layer (153 parameters). Only a win of hybrid over twin would be evidence that the quantum layer helps.
- **Training:** Adam, learning rate 0.02, 60 epochs, batch 64, small initial angles; fixed in advance, not tuned. Each fit is repeated with 3 seeds, which are averaged within each fold. The circuits ran on a faster exact simulator written for this follow-up; its outputs and gradients agree with PennyLane to rounding error (`qann/test_fast_circuit.py`).

| Model | PCA d=4 | PCA d=6 | PCA d=8 | Cluster d=4 | Cluster d=6 | Cluster d=8 |
|---|---:|---:|---:|---:|---:|---:|
| qnn | 13.56 ± 1.95 | 10.98 ± 1.26 | 9.88 ± 2.16 | 16.37 ± 1.56 | 15.63 ± 2.17 | 13.23 ± 2.94 |
| hybrid | 14.50 ± 2.52 | 10.97 ± 1.96 | 9.78 ± 3.30 | 16.78 ± 1.49 | 15.41 ± 1.26 | 13.73 ± 2.61 |
| twin | 14.31 ± 1.69 | 10.05 ± 1.65 | 8.96 ± 3.11 | 16.20 ± 1.35 | 14.62 ± 1.33 | 12.45 ± 3.28 |
| vqr | 13.78 ± 1.54 | 11.70 ± 1.50 | 11.41 ± 2.12 | 17.30 ± 1.10 | 17.40 ± 2.17 | 15.34 ± 1.84 |
| mlp | 14.51 ± 0.99 | 12.10 ± 1.45 | 10.81 ± 1.65 | 16.44 ± 1.03 | 14.96 ± 1.18 | 13.28 ± 1.97 |
| rbf_krr | 13.14 ± 2.69 | 9.60 ± 1.76 | 8.19 ± 2.58 | 15.45 ± 1.63 | 13.71 ± 1.85 | 11.26 ± 2.27 |

- **The stronger design helps.** At PCA, d = 8 qnn improves on the vqr by 1.54 RMSE and hybrid by 1.63, both in 5 of 5 folds. Readout, input scaling, starting angles, epochs and learning rate changed together, so the gain cannot be assigned to one of them.
- **The quantum layer does not help.** The twin beats hybrid in 5 of 5 folds at PCA, d = 8, by 0.82 RMSE on average. Over all setups hybrid wins 4 of 30 fold comparisons. The one setup where a quantum network has the lowest mean of the three is PCA, d = 4 (qnn 13.56 against twin 14.31), a difference below the fold SD.
- **It is not only overfitting.** The twin also fits the training rows better: final training error 0.057 against 0.079 for hybrid (standardised target).
- **The RBF kernel stays ahead** (8.19): it beats qnn and hybrid in 5 of 5 folds.
- **Cost.** One hybrid fit at d = 8 took 145 s against 3.8 s for the twin, with several fits running in parallel.
- **Caution:** the vqr and MLP results use one seed, the new networks 3.

**More qubits (10 and 12).** The same experiment was repeated with larger circuits, PCA inputs only. Each extra qubit also adds one input, and every model gets the same inputs.

| Model | 4 qubits | 6 qubits | 8 qubits | 10 qubits | 12 qubits |
|---|---:|---:|---:|---:|---:|
| qnn | 13.56 ± 1.95 | 10.98 ± 1.26 | 9.88 ± 2.16 | 10.07 ± 2.56 | 9.75 ± 2.35 |
| hybrid | 14.50 ± 2.52 | 10.97 ± 1.96 | 9.78 ± 3.30 | 9.68 ± 3.25 | 9.63 ± 2.86 |
| twin | 14.31 ± 1.69 | 10.05 ± 1.65 | 8.96 ± 3.11 | 8.87 ± 2.86 | 8.15 ± 2.29 |
| rbf_krr | 13.14 ± 2.69 | 9.60 ± 1.76 | 8.19 ± 2.58 | 8.04 ± 2.36 | 8.44 ± 2.23 |
| hybrid − twin | 0.19 | 0.91 | 0.82 | 0.81 | 1.48 |

- **More qubits do not bring an advantage.** The hybrid network is 0.82 RMSE behind its twin at 8 qubits, 0.81 at 10 and 1.48 at 12. It beats the twin in 0 of 5 folds at 10 qubits and 1 of 5 at 12.
- **The quantum networks stop improving after 8 qubits:** hybrid goes from 9.78 to 9.63 and qnn from 9.88 to 9.75, far below the fold SD. The twin goes from 8.96 to 8.15, also within the fold SD.
- **GPU.** These circuits ran on an NVIDIA RTX 3060 in single precision. The same 10-qubit fits on CPU and GPU gave the same RMSE to within 0.001 (hybrid 8.3423 and 8.3425), and the GPU was 4.4 (qnn) and 4.8 (hybrid) times faster.

## Diagnostics

- **Unit test:** the simulated q_product Gram matrix equals the closed form ∏ cos²(γ(x_j − x'_j)/2) for d =
  4, 6, 8 (largest error 3.0e-15, tolerance 1e-10).
- **Kernel concentration** (fold 0, 600 subsample rows, PCA inputs): at γ = 1 the mean
  off-diagonal q_iqp kernel value falls from 0.41 (2 qubits) to 0.008
  (10 qubits); q_product falls from 0.55 to 0.17. The entangling kernel
  concentrates much faster, so its useful bandwidth shrinks as qubits are added.
- **VQR gradient variance** at random initialisation (60 starts, mean over all parameters):
  with 3 layers it falls from 7.7e-02 (2 qubits) to 4.3e-04 (10 qubits).

![Kernel concentration](figures/fig3_kernel_concentration.png)
![Gradient variance](figures/fig4_vqr_gradient_variance.png)
![VQR training curves](figures/fig5_vqr_training_curves.png)

## How to run

PennyLane needs numpy ≥ 2, which does not fit the Anaconda environment used for Studies 1 and 2, so Study 3 runs
in its own virtual environment (Python 3.12.3, numpy 2.5.5, scipy 1.18.1, scikit-learn
1.10.0, pandas 3.1.2, PennyLane 0.45.1; full list in `results/environment.json`).

```
python -m venv C:/Users/<you>/venvs/ct_qml          # a short path: Windows path-length limit
C:/Users/<you>/venvs/ct_qml/Scripts/python -m pip install numpy scipy scikit-learn pandas pyarrow matplotlib pennylane lxml openpyxl
set PY=C:/Users/<you>/venvs/ct_qml/Scripts/python

%PY% quantum_ml/run_quantum.py --stage all --fast   # smoke test, writes to quantum_ml/results_fast/
%PY% quantum_ml/run_quantum.py --stage all          # check + cv + diagnostics + figures (no test set)
%PY% quantum_ml/run_quantum.py --stage final        # once, after reading results/cv_summary.csv
%PY% quantum_ml/qann/run_qann.py                    # follow-up: quantum neural networks (CV only)
%PY% quantum_ml/qann/run_gpu.py --qubits 12         # larger circuits, also --qubits 10 (needs PyTorch + NVIDIA GPU)
%PY% quantum_ml/build_quantum_report.py             # README.md + Report4_Quantum_ML.docx/.pdf
```

Runtime on this machine: check 0.8 s, cv 15.8 min, diagnostics 38.6 s,
final 72.9 s (about 18 min in total).

## Code layout

| File | Role |
|---|---|
| `run_quantum.py` | entry point: command line, stage order, runtime |
| `settings.py` | every fixed choice (grids, seeds, epochs) and the `--fast` settings |
| `data.py` | split, PCA / cluster inputs, angle map, subsample (imports Studies 1 and 2) |
| `stages.py` | check, cv, final, diagnostics |
| `figures.py` | all figures |
| `models/gp.py` | GP / kernel ridge solver and inner-CV tuning, shared by the three kernel models |
| `models/quantum_states.py` | statevector simulation and the fidelity kernel |
| `models/q_product.py`, `q_iqp.py`, `rbf_krr.py`, `vqr.py`, `mlp.py`, `hgb.py` | one file per model, same interface |
| `build_quantum_report.py` | this README and Report 4, with the number cross-check |

## Limitations

- **Simulation only.** Exact, noise-free statevectors. No shot noise, no device noise, no hardware run. On
  hardware every kernel value would be estimated from a finite number of shots, which adds noise.
- **Subsample.** The kernel models need an n × n Gram matrix, so all models except hgb_full train on
  20 slices per patient. hgb_full shows that the subsample costs accuracy.
- **At most 8 inputs.** One input per qubit, so the models see far less of the data than the
  earlier studies did.
- **The vqr and the MLP are not tuned.** A tuned vqr could do better; so could a tuned MLP.
- **Few folds and one test set.** Five folds and 20 test patients; small
  differences between models are not meaningful.

## Changes from the agreed plan

1. The virtual environment lives at a short path outside the project (`C:/Users/<you>/venvs/ct_qml`): inside
   `quantum_ml/` the file paths of scikit-learn exceed the Windows path-length limit.
2. The gradient-variance figure shows the variance averaged over all parameters. The first parameter alone is
   misleading: with one layer its gradient is exactly zero (3.6e-33),
   because after one ring of CNOTs the ⟨Z₀⟩ readout no longer depends on qubit 0's rotation. Both columns are in
   `results/vqr_gradient_variance.csv`.
3. In `--fast` mode the final stage scores a CV fold's validation patients instead of the test set, so the smoke
   test never reads the test patients.
4. After the final stage, the code was split into one module per model (same computations). The refactored code
   was re-run on the CV and diagnostics (never on the test set) and reproduced every saved metric exactly.
