"""Model registry: one module per model, all with the same interface.

Every model module defines
    NAME            the model's name in the result files
    run(data)       train on `data` (a models.common.FitData) and evaluate on its evaluation rows;
                    returns a dict with rmse, mae, r2, fit_time, pred_time, best_params and any extras
                    (GP interval coverage, parameter count, VQR loss curve).
Because the interface is shared, the stages can loop over MODELS without knowing what each model is, and every
model is guaranteed to see exactly the same inputs and the same training subsample.
"""
from __future__ import annotations

from . import hgb, mlp, q_iqp, q_product, rbf_krr, vqr

REGISTRY = {
    "q_product": q_product,
    "q_iqp": q_iqp,
    "vqr": vqr,
    "rbf_krr": rbf_krr,
    "mlp": mlp,
    "hgb_sub": hgb.Subsample,
    "hgb_full": hgb.Full,
}
