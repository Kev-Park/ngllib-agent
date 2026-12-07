"""Search task: declare verb, reward/termination, spawn weighting (no network)."""

import json

import numpy as np
import pandas as pd
import pytest

from ngllib_agent.search import (FlipSearchProvider, SearchRewardConfig, TargetIndex,
                                 make_search_reward_factory, make_search_termination_factory)
from ngllib_agent.wrappers.action import ActionSpec, decode

VOX = np.array([4.0, 4.0, 40.0])
TARGET_NM = np.array([100_000.0, 100_000.0, 100_000.0])


def obs_at(nm):
    return {"position": (np.asarray(nm, float) / VOX).tolist()}


def test_declare_verb_decodes_to_noop_edit_with_flag():
    spec = ActionSpec(verbs=6)
    a = decode([5, 0, 4, 4, 4, 4], spec)
    assert a["action_type"] == 3 and a["declare"] == 1
    assert not a["delta_pos"].any() and not a["delta_orient"].any() and not a["delta_proj_scale"].any()
    assert "declare" not in decode([1, 0, 4, 4, 4, 4], spec)      # rotate carries no flag


def test_declare_needs_six_verbs():
    with pytest.raises(ValueError):
        decode([5, 0, 4, 4, 4, 4], ActionSpec(verbs=5))


@pytest.fixture
def factories():
    idx = TargetIndex(TARGET_NM[None, :])
    cfg = SearchRewardConfig(eps_um=3.0, wrong_declare_penalty=-0.02)
    return (make_search_termination_factory(idx, cfg)({}), make_search_reward_factory(idx, cfg)({}), idx)


def test_declare_within_eps_terminates_with_success(factories):
    term, rew, _ = factories
    o = obs_at(TARGET_NM + [2000.0, 0, 0])          # 2 um away
    t = term(o, {"declare": 1}, o)
    assert t and rew(o, {"declare": 1}, o, t) == 1.0


def test_wrong_declare_is_penalised_and_continues(factories):
    term, rew, _ = factories
    o = obs_at(TARGET_NM + [5000.0, 0, 0])          # 5 um away
    t = term(o, {"declare": 1}, o)
    assert not t and rew(o, {"declare": 1}, o, t) == pytest.approx(-0.02)


def test_non_declare_steps_are_free_without_shaping(factories):
    term, rew, _ = factories
    o = obs_at(TARGET_NM)                            # even ON the target
    assert not term(o, {"action_type": 3}, o) and rew(o, {"action_type": 3}, o, False) == 0.0


def test_optional_shaping_rewards_approach():
    idx = TargetIndex(TARGET_NM[None, :])
    rew = make_search_reward_factory(idx, SearchRewardConfig(shaping_coef=1.0, shaping_scale_um=10.0))({})
    far, near = obs_at(TARGET_NM + [30_000.0, 0, 0]), obs_at(TARGET_NM + [10_000.0, 0, 0])
    assert rew(near, {}, far, False) > 0 > rew(far, {}, near, False)


def _sites():
    return pd.DataFrame({"site_id": [7], "cx": [TARGET_NM[0]], "cy": [TARGET_NM[1]], "cz": [TARGET_NM[2]],
                         "points_nm": [json.dumps([TARGET_NM.tolist()])]})


def test_near_spawns_respect_distance_band_and_eps():
    idx = TargetIndex(TARGET_NM[None, :])
    prov = FlipSearchProvider(_sites(), idx, None, near_scale_um=10.0, min_um=4.0, max_um=60.0, eps_um=3.0)
    rng = np.random.default_rng(0)
    d = []
    for _ in range(300):
        st, info = prov(rng, None)
        d.append(info["nearest_target_um"])
        assert st["segments"] == [] and info["spawn"] == "near"
    d = np.asarray(d)
    assert d.min() >= 3.0 and d.max() <= 60.0 + 1e-6
    assert np.mean(d < 15) > np.mean(d > 30)        # density falls with distance


def test_uniform_fraction_uses_the_skeleton_provider():
    idx = TargetIndex(TARGET_NM[None, :])
    far = (TARGET_NM + [500_000.0, 0, 0]) / VOX

    def skel(rng, options):
        return {"position": far.tolist(), "segments": ["1"]}, {}

    prov = FlipSearchProvider(_sites(), idx, skel, uniform_frac_start=1.0)
    st, info = prov(np.random.default_rng(1), None)
    assert info["spawn"] == "uniform" and np.allclose(st["position"], far)


def test_six_verbs_keep_every_earlier_verb():
    spec = ActionSpec(verbs=6)
    assert decode([4, 0, 4, 4, 4, 8], spec)["delta_xs_scale"][0] != 0      # xs_zoom still decodes
    assert decode([3, 5, 4, 4, 4, 4], spec)["action_type"] == 2              # double_click
