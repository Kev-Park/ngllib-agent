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


def test_declare_terminates_ends_on_a_wrong_declare_with_the_penalty():
    idx = TargetIndex(TARGET_NM[None, :])
    cfg = SearchRewardConfig(eps_um=1.0, declare_terminates=True)
    term, rew = make_search_termination_factory(idx, cfg)({}), make_search_reward_factory(idx, cfg)({})
    far, on = obs_at(TARGET_NM + [5000.0, 0, 0]), obs_at(TARGET_NM + [500.0, 0, 0])
    assert term(far, {"declare": 1}, far) and rew(far, {"declare": 1}, far, True) == pytest.approx(-0.02)
    assert term(on, {"declare": 1}, on) and rew(on, {"declare": 1}, on, True) == 1.0
    assert not term(on, {"action_type": 3}, on)          # only a declare ends it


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
    assert d.min() >= 4.0 and d.max() <= 60.0 + 1e-6
    assert np.mean(d < 15) > np.mean(d > 30)        # density falls with distance


def test_crowded_anchor_is_redrawn_not_spawned_inside_min_um():
    # site 7 sits in a 4 um target grid: every offset in [4, 10] um lands < 4 um from a target
    g = np.arange(-16_000.0, 16_001.0, 4000.0)
    grid = TARGET_NM + np.stack(np.meshgrid(g, g, g), -1).reshape(-1, 3)
    clear = TARGET_NM + [1_000_000.0, 0, 0]
    idx = TargetIndex(np.vstack([grid, clear[None]]))
    sites = pd.DataFrame({"site_id": [7, 8], "cx": [TARGET_NM[0], clear[0]], "cy": [TARGET_NM[1], clear[1]],
                          "cz": [TARGET_NM[2], clear[2]], "points_nm": ["[]", "[]"]})
    prov = FlipSearchProvider(sites, idx, None, min_um=4.0, max_um=10.0, eps_um=1.0)
    rng = np.random.default_rng(0)
    for _ in range(50):
        _, info = prov(rng, None)
        assert info["nearest_target_um"] >= 4.0 and info["anchor_site"] == 8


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
