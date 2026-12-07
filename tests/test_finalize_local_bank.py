"""Acceptance rule of scripts/finalize_local_bank.py (no data, no network)."""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from finalize_local_bank import accept  # noqa: E402


def _gate():
    return pd.DataFrame({"site_id": [1, 2, 3, 4, 5],
                         "targeted": [True, False, False, True, True],
                         "explained": [1.0, 1.0, 1.0, 0.9, 1.0],
                         "error": [None, None, None, None, "boom"]})


def test_gate_only_needs_targeted_clean_and_no_error():
    assert accept(_gate(), None, None, 196)["passes"].tolist() == [True, False, False, False, False]


def test_near_edit_point_rescues_untargeted_and_visibility_filters():
    vis = pd.DataFrame({"site_id": [1, 2, 3, 4, 5], "own_px_max": [500, 300, 300, 900, 900],
                        "own_dist_nm": [0.0, 200.0, 2000.0, 0.0, 0.0]})
    out = accept(_gate(), vis, 500.0, 196)
    assert out["passes"].tolist() == [True, True, False, False, False]
    vis.loc[0, "own_px_max"] = 100                    # too small to see
    assert not accept(_gate(), vis, 500.0, 196)["passes"].iloc[0]


def test_visibility_without_distance_column_keeps_targeted_rule():
    vis = pd.DataFrame({"site_id": [1, 2], "own_px_max": [500, 500]})
    out = accept(_gate(), vis, None, 196)
    assert out["passes"].tolist() == [True, False, False, False, False]
    assert np.isnan(out["own_dist_nm"]).all()
