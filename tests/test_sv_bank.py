"""build_sv_bank: overlap-free rule selection (no network)."""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from build_sv_bank import overlap_free, reversed_ops, verdict  # noqa: E402


def test_overlap_free_keeps_earliest_and_one_rule_per_supervoxel():
    g = pd.DataFrame({"site_id": [1, 2, 3], "atom_new": [10, 20, 30], "drawn_as": [11, 21, 31]})
    atoms = pd.Series({1: [5, 6], 2: [6, 7], 3: [8]})
    keep, ids, new, out = overlap_free(g, atoms)
    assert keep == [1, 3]                               # site 2 shares sv 6 with the earlier site 1
    assert sorted(ids.tolist()) == [5, 6, 8]
    rule = dict(zip(ids.tolist(), zip(new.tolist(), out.tolist())))
    assert rule[6] == (10, 11) and rule[8] == (30, 31)


def test_reversed_ops_flags_only_the_toggled_op():
    det = {1: {"added": [[1, 2]], "removed": []}, 2: {"added": [], "removed": [[2, 1]]},
           3: {"added": [[7, 8]], "removed": []}}
    assert reversed_ops(det, {1: 10, 2: 20, 3: 30}) == {1}


def test_verdict_finalize_rule():
    import numpy as np
    import pandas as pd
    v = pd.DataFrame({"site_id": [1, 2, 3, 4, 5], "passes": [True, False, False, True, False],
                      "targeted": [True, False, False, True, False],
                      "explained": [1.0, 1.0, 1.0, 1.0, 0.9], "error": [None] * 5,
                      "own_px_max": [500, 500, 500, 50, 500], "own_dist_nm": [0.0, 60.0, 300.0, 0.0, 10.0]})
    assert verdict(v).tolist() == [True, False, False, True, False]
    got = verdict(v, near_nm=100, min_own_px=196)
    # near-miss rescued; far miss, invisible and unexplained rejected
    assert got.tolist() == [True, True, False, False, False]
    assert np.dtype(got.dtype) == bool
