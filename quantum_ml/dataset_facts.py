"""Descriptive facts about the data for Report 4's discussion (development patients only).
  python quantum_ml/dataset_facts.py      # writes results/dataset_facts.json
"""
import json

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV

from data import HERE, cs, load_split

dev, _test, _ = load_split()
del _test
X, y, g = cs.to_arrays(dev)
prep = cs.Prep().fit(X)
Z = prep.transform(X)
ev = PCA(12, svd_solver="full").fit(Z).explained_variance_ratio_.cumsum()
o = np.lexsort((y, g))                                        # slices of each patient in body order
same = g[o][1:] == g[o][:-1]
i, j = np.random.default_rng(0).integers(0, len(y), (2, 20000))
rmse = []
for tr, va in cs.grouped_folds(g, 5, 42):                     # linear model on 8 PCA components, all training rows
    pr = cs.Prep().fit(X[tr])
    pc = PCA(8, svd_solver="full").fit(pr.transform(X[tr]))
    m = RidgeCV().fit(pc.transform(pr.transform(X[tr])), y[tr])
    rmse.append(cs.regression_metrics(y[va], m.predict(pc.transform(pr.transform(X[va]))))["rmse"])
facts = {"n_rows": len(y), "n_unique_targets": len(np.unique(y)), "n_features": X.shape[1],
         "n_varying_features": Z.shape[1], "zero_share": float((X == 0).mean()),
         "median_gap_between_slices": float(np.median(np.diff(y[o])[same])),
         "pca_variance_8": float(ev[7]), "pca_variance_12": float(ev[11]),
         "distance_adjacent_slices": float(np.median(np.linalg.norm(np.diff(Z[o], axis=0), axis=1)[same])),
         "distance_random_slices": float(np.median(np.linalg.norm(Z[i] - Z[j], axis=1))),
         "linear_cv_rmse_pca8": float(np.mean(rmse))}
(HERE / "results" / "dataset_facts.json").write_text(json.dumps(facts, indent=2))
print(json.dumps(facts, indent=2))
