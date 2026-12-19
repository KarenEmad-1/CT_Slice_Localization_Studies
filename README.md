# CT Slice Localization Studies: Feature Selection, Clustering and Quantum Machine Learning

Predict **where an axial CT slice sits in the body** (0 = head, 100 = feet) from 384 polar-histogram features, while using as few features as possible.

Coursework for **DS630 – Advanced Bayesian Inference** (M.Sc. in Data Science). It contains three studies:

1. **Feature selection and dimensionality reduction:** 11 selection methods and 3 extraction methods, compared under one leak-free protocol.
2. **Simple feature clustering:** groups of look-alike features, each replaced by its average. This reduces 379 features to 17 and slightly improves accuracy.
3. **Quantum machine learning (simulation):** quantum kernels and variational circuits against matched classical models. No quantum advantage was found.

---

## Key results

Final test on **20 held-out patients**, used once after every choice was fixed. The model is gradient boosting (HGB) unless stated otherwise. RMSE is in units of slice position (0–100).

| Feature set | Inputs | Test RMSE | Test R² |
|---|---:|---:|---:|
| Mean predictor (reference) | 0 | 21.90 | −0.04 |
| All features (baseline) | 379 | 5.24 | 0.941 |
| PCA (Study 1) | 80 | 4.94 | 0.947 |
| RFE with Ridge (Study 1) | 160 | 5.05 | 0.945 |
| **Cluster averages (Study 2)** | **17** | **4.63** | **0.954** |

The 17 cluster averages give the lowest test error, using about 4.5% as many inputs as the full model.

Study 3 is reported separately [below](#study-3-quantum-machine-learning-simulation), because its models use at most 8 inputs and most train on a small subsample.

---

## Data

The data is **not included** in this repository. It is the public UCI dataset *Relative location of CT slices on axial axis*:

- about 53,500 CT slices from 97 patients;
- 384 features: 240 describe bone and 144 describe air, as polar histograms of rings × sectors;
- target `reference`: slice position from 0 to 100.

Download it from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/206/relative+location+of+ct+slices+on+axial+axis) and save it in the project folder as `slice_localization_data.xlsx` or `slice_localization_data.csv`. If you use the CSV, pass `--data slice_localization_data.csv`. The first run caches it to `data/ct_slices.parquet`.

---

## Evaluation protocol

All three studies use the same patient split, folds and metrics. Studies 1 and 2 are directly comparable; Study 3 also limits the inputs and training rows, as described in its section.

- **Exact duplicate rows are dropped.** Then **patients** are split: 77 for development, 20 held out for testing (seed 42).
- **The test patients are touched only once,** in the final stage. Nothing is tuned afterwards.
- **5-fold cross-validation grouped by patient.** No patient appears in both training and validation.
- **No leakage.** Inside every fold, everything is fitted on the training patients only: dropping constant columns, scaling, feature selection, extraction or clustering, and the model.
- **Models (Studies 1 and 2):** Ridge regression, with α tuned by an inner grouped CV, and `HistGradientBoostingRegressor`.
- **Metrics:** RMSE (primary), MAE and R². Study 1 compares methods against the baseline with the Nadeau–Bengio corrected resampled t-test and a Holm correction.

---

## Study 1: Feature selection and dimensionality reduction

`ct_study.py` compares 14 methods, each at several sizes: k = 5–160 features, or 5–80 components.

| Family | Methods |
|---|---|
| Filter | variance, F-test, Spearman correlation, mutual information, correlation filter |
| Wrapper | recursive feature elimination (Ridge), sequential forward selection (Ridge) |
| Embedded | Lasso path, elastic net, random-forest impurity, random-forest permutation importance |
| Extraction | PCA, PLS, LDA on binned target |

The study also reports how stable each method's selection is across folds, how much the methods agree with each other, and how long each one takes.

`addendum_feature_identification/` adds a section to the report that lists the **exact features** each method selected, verified against the stored fold selections.

**Known issues in Study 1:**

- Sequential forward selection (SFS) only searches the F-test's top 40 features, so SFS at k = 40 returns exactly those 40.
- The baseline appears as two rows per model in `results/summary.csv`, because the number of non-constant features varies by fold (378 or 379).
- The grid of feature counts stops at 160, and the filter methods had not levelled off by then.
- Cross-validation is a single repeat of 5 folds.

## Study 2: Simple feature clustering

`feature_clustering_simple/run_simple.py`:

1. **Compare.** Measure the similarity between features as |Spearman ρ|; the distance is 1 − |ρ|.
2. **Group.** Run average-linkage hierarchical clustering and cut the tree into **24 groups**.
3. **Average.** Replace each group by the equal-weight mean of its standardised, sign-aligned members.
4. **Trim.** Drop the groups with fewer than 5 members, which leaves **17 features**.

Averaging is the key step. With 24 groups, cross-validated RMSE (HGB) is **6.77** for group averages, against **10.32** for keeping one member (the medoid) per group, and **6.93** for all 379 features.

`feature_clustering_simple/concepts_guide.html` is a study guide to every concept the method uses.

## Study 3: Quantum machine learning (simulation)

`quantum_ml/` asks whether quantum models predict slice position better than classical ones when both get the same inputs, training rows and protocol. Each input uses one qubit (4, 6 or 8), and the circuits are simulated exactly, without noise or real quantum hardware.

Test results on the same 20 held-out patients, with 8 PCA components as inputs. All models train on 20 slices per patient, except the last row:

| Model | Type | CV RMSE | Test RMSE |
|---|---|---:|---:|
| IQP kernel (`q_iqp`) | quantum, entangling | 8.70 | 6.01 |
| Product kernel (`q_product`) | quantum, no entanglement | 8.58 | 6.36 |
| Variational circuit (`vqr`) | quantum | 11.41 | 9.86 |
| RBF kernel (`rbf_krr`) | classical | 8.19 | 6.07 |
| Neural network (`mlp`) | classical | 10.81 | 8.86 |
| HGB, same subsample (`hgb_sub`) | classical | 9.51 | 6.86 |
| HGB, all training rows (`hgb_full`) | classical | 8.37 | **5.60** |

- **No quantum advantage.** The best quantum kernel and the classical RBF kernel are effectively tied on the test patients (6.01 and 6.07), and the RBF kernel is ahead in cross-validation.
- **Larger quantum networks do not change this.** In a follow-up (cross-validation only), a hybrid quantum network had a higher mean RMSE than its classical twin at every size from 4 to 12 qubits with PCA inputs.
- **This applies to this dataset and scale,** not to quantum computing in general.

Full details are in the [Study 3 README](quantum_ml/README.md) and [Report 4](quantum_ml/Report4_Quantum_ML.pdf).

---

## Repository layout

```
.
├── ct_study.py                         Study 1 pipeline (EDA, CV, report, final test)
├── requirements.txt
├── CT Slice Localization ... Study.docx / .pdf      Study 1 report
├── results/                            Study 1 CV and test results (CSV, JSON)
├── figures/                            Study 1 figures
├── addendum_feature_identification/    Study 1 addendum: exact selected features
├── feature_clustering_simple/          Study 2
│   ├── run_simple.py                   CV, pruning check and final test
│   ├── build_simple_report.py          Figures and report
│   ├── Report3_Simple_Feature_Clustering.docx / .pdf
│   ├── concepts_guide.html             Study guide
│   ├── results/                        Study 2 results (CSV, JSON)
│   └── figures/
├── quantum_ml/                         Study 3
│   ├── run_quantum.py                  Checks, CV, diagnostics and final test
│   ├── models/                         One file per model
│   ├── qann/                           Follow-up: quantum neural networks
│   ├── Report4_Quantum_ML.docx / .pdf
│   ├── presentation/                   Slides and the scripts that build them
│   ├── results/                        Study 3 results (CSV, JSON)
│   └── figures/
└── report_tools/                       Helpers for building the Word reports
```

---

## Reproducing the results

Studies 1 and 2 were tested with Python 3.11.5, NumPy 1.26.3, pandas 2.2.2, SciPy 1.11.4 and scikit-learn 1.2.2.

```bash
pip install -r requirements.txt

# Study 1
python ct_study.py --stage all --fast     # quick smoke test
python ct_study.py --stage all            # EDA + CV + report (never touches the test patients)
python ct_study.py --stage final          # held-out test, run once

# Study 1 addendum
python addendum_feature_identification/identify_selected_features.py
python addendum_feature_identification/build_addendum_report.py

# Study 2
python feature_clustering_simple/run_simple.py --stage all     # or: cv / prune / final_test
python feature_clustering_simple/build_simple_report.py
```

Run `python ct_study.py --help` for all options.

Study 3 needs its own virtual environment, because PennyLane requires NumPy 2 or later. The [Study 3 README](quantum_ml/README.md#how-to-run) gives the setup. With that environment active:

```bash
# Study 3
python quantum_ml/run_quantum.py --stage all --fast   # quick smoke test
python quantum_ml/run_quantum.py --stage all          # checks + CV + diagnostics + figures (no test patients)
python quantum_ml/run_quantum.py --stage final        # held-out test, run once
python quantum_ml/qann/run_qann.py                    # follow-up networks (CV only)
python quantum_ml/build_quantum_report.py
```
