"""Data and inputs for Study 3, built from the Study 1 and Study 2 code (imported, not copied).

Everything that learns from data (Prep, PCA, clustering, the |Spearman| ranking, the angle map) is fitted on
the FITTING rows only: the training patients of a fold, or the 77 development patients in the final stage.
The other arrays passed in are only transformed.

Libraries:
  numpy                  arrays and random numbers
  sklearn.decomposition  PCA, for the 'pca' input type
  ct_study (Study 1)     data loading, the patient split, the grouped folds, Prep (drop constant columns +
                         standardise), metrics and HGB
  run_simple (Study 2)   the feature clustering (K = 24, keep clusters with >= 5 members) and |Spearman|
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from settings import SEED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "feature_clustering_simple"))
import ct_study as cs  # noqa: E402
import run_simple as rs  # noqa: E402


def load_split():
    """The Study 1 patient split (seed 42): 77 development patients and 20 held-out test patients."""
    cfg = cs.Config()
    cfg.cache_path = str(ROOT / "data" / "ct_slices.parquet")
    cfg.data_path = str(ROOT / "slice_localization_data.xlsx")
    dev, test = cs.split_dev_test(cs.load_data(cfg), cfg)
    return dev, test, cfg


def build_inputs(Xfit, yfit, others, kind, dmax):
    """Build the input columns, ordered so that the first d columns are the d-qubit input.

    kind='pca':     Prep -> PCA; columns = the first dmax principal components.
    kind='cluster': Study 2 cluster averages (K = 24, clusters with >= 5 members), ranked by |Spearman| with
                    the target on the fitting rows; columns = the top dmax.
    Returns (fitting-row inputs, list of inputs for each array in `others`, metadata).
    """
    # Study 1's Prep: drop columns that are constant in the fitting rows, then standardise (mean 0, SD 1).
    # It is FITTED on Xfit only; `others` (validation / test rows) are only transformed with those values.
    prep = cs.Prep().fit(Xfit)
    Zfit, Zo = prep.transform(Xfit), [prep.transform(o) for o in others]
    if kind == "pca":
        # principal components of the fitting rows; column 0 explains the most variance, column 1 the next, ...
        pca = PCA(n_components=dmax, svd_solver="full").fit(Zfit)
        return pca.transform(Zfit), [pca.transform(z) for z in Zo], {}
    # Study 2's pipeline: cluster the features (|Spearman| similarity, 24 clusters) and average each cluster
    feats, keep, _lab, _reps, _sizes = rs.build_features(Xfit[:, prep.keep_], Zfit, yfit, Zo,
                                                         K=rs.K_FINAL, min_size=rs.MIN_SIZE)
    feats = [f[:, keep] for f in feats]                         # the kept cluster averages (>= 5 members)
    rel = rs.abs_spearman(feats[0], yfit)                       # relevance to slice position (fitting rows)
    # most relevant first, so that the first d columns are the top-d inputs for any d;
    # 'stable' keeps the original order for ties, so the result is reproducible
    order = np.argsort(-rel, kind="stable")[:dmax]
    if len(order) < dmax:
        raise ValueError(f"only {len(order)} kept clusters, need {dmax}")
    meta = {"n_kept_clusters": int(keep.sum()), "top_abs_spearman": rel[order].round(4).tolist()}
    return feats[0][:, order], [f[:, order] for f in feats[1:]], meta


class AngleMap:
    """Map each input to a rotation angle in [0, pi], using the fitting rows' 1st and 99th percentiles.
    Values outside that range are clipped. All models (quantum and classical) receive these angles."""

    def __init__(self, pct):
        self.pct = pct

    def fit(self, F):
        # per input column: its 1st and 99th percentile on the fitting rows (robust to a few extreme values)
        self.lo_, self.hi_ = np.percentile(F, self.pct, axis=0)
        return self

    def transform(self, F):
        # rescale lo..hi to 0..1, clip anything outside to 0 or 1, then multiply by pi -> angle in [0, pi]
        return np.pi * np.clip((F - self.lo_) / (self.hi_ - self.lo_), 0.0, 1.0)


def subsample(groups, n_per, seed=SEED):
    """n_per random rows per patient (all rows if a patient has fewer). Returns sorted row indices.
    Simulating a quantum kernel needs an n x n Gram matrix, so the kernel models (and, for a fair comparison,
    every other model except hgb_full) train on this subsample."""
    rng = np.random.default_rng(seed)                  # seeded: the same subsample every run
    out = []
    for p in np.unique(groups):                         # every patient contributes equally
        idx = np.flatnonzero(groups == p)               # this patient's rows
        out.append(rng.choice(idx, min(n_per, len(idx)), replace=False))   # pick n_per of them, no repeats
    return np.sort(np.concatenate(out))
