"""hgb_sub and hgb_full: histogram gradient boosting, the model behind the earlier studies' best results.

Both use Study 1's own HGB (ct_study.evaluate: 200 iterations, learning rate 0.1, no early stopping, seed 42),
on the same d angle inputs as every other model.
  hgb_sub    trains on the subsample (20 slices per patient): the like-for-like classical comparison.
  hgb_full   trains on ALL training rows: shows how much the subsample costs.
"""
from __future__ import annotations

from data import cs


class Subsample:
    NAME = "hgb_sub"

    @staticmethod
    def run(data):
        return cs.evaluate("hgb", data.A, data.y, data.g, data.A_eval, data.y_eval, data.cfg)


class Full:
    NAME = "hgb_full"

    @staticmethod
    def run(data):
        return cs.evaluate("hgb", data.A_all, data.y_all, data.g_all, data.A_eval, data.y_eval, data.cfg)
