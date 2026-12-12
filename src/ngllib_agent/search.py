"""Error-search task: find ANY flipped error in the scene and declare it.

World: the simulator draws the phase's local-flip table (ngllib flip_* dataset
fields, set from `env.flip`): every gated site of the phase shows its error,
everything else is the fixed v783 state. Design: SEARCH_TASK_DESIGN.md with
the 2026-12-06 decisions --

  * declare (verb 5, `action.verbs: 6`) at the CROSSHAIR (viewer position);
  * success = declare within `eps_um` of any target site's edit points
    (anisotropic: positions in nm); the episode ENDS on the first find;
  * any other declare costs `wrong_declare_penalty` and the episode goes on;
  * no shaping by default; `shaping_coef` > 0 adds a potential-based
    inverse-distance bonus for approaching the nearest target (an option);
  * spawns are weighted toward flipped sites -- distance drawn from an
    exponential (`near_scale_um`) -- mixed with uniform spawns on any neuron
    (`uniform_frac`, optionally annealed start -> end over `anneal_steps`).

Targets are the phase's sites that passed the CPU gate (ngllib
scripts/gate_local_flips.py): `search.sites` (local_sites.parquet) filtered
by `search.gate` and `search.phase`.
"""

from __future__ import annotations

import json
import os
import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

VOXEL_NM = np.array([4.0, 4.0, 40.0])
_TARGETS: dict = {}


def load_targets(sites_path: str, gate_path: str, phase: str):
    """(site table rows, all target points nm [N,3], point -> site index) for
    the phase's gate-passing sites; cached per process."""
    key = (sites_path, gate_path, phase)
    if key not in _TARGETS:
        import pandas as pd
        sites = pd.read_parquet(sites_path)
        sites = sites[sites[f"in_{phase}"].astype(bool)]
        if gate_path:   # sv banks: in_<phase> is already the accepted, drawn set
            gate = pd.read_parquet(gate_path)
            ok = set(gate.loc[gate["passes"].astype(bool), "site_id"])
            sites = sites[sites["site_id"].isin(ok)]
        sites = sites.reset_index(drop=True)
        pts, owner = [], []
        for i, p in enumerate(sites["points_nm"]):
            q = np.asarray(json.loads(p), float).reshape(-1, 3)
            pts.append(q); owner += [i] * len(q)
        pts = np.concatenate(pts) if pts else np.zeros((0, 3))
        sites = sites.drop(columns="points_nm")      # parsed above; the strings are per-process dead weight
        _TARGETS[key] = (sites, pts, np.asarray(owner, int))
    return _TARGETS[key]


class TargetIndex:
    """Nearest target point to a position (nm), via a KD-tree."""

    def __init__(self, pts_nm: np.ndarray):
        from scipy.spatial import cKDTree
        self.pts = np.asarray(pts_nm, float)
        self.tree = cKDTree(self.pts) if len(self.pts) else None

    def nearest(self, pos_nm) -> tuple[float, int]:
        if self.tree is None:
            return math.inf, -1
        d, i = self.tree.query(np.asarray(pos_nm, float))
        return float(d), int(i)


# --------------------------------------------------------------------------
# reward / termination
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class SearchRewardConfig:
    eps_um: float = 1.0
    success: float = 1.0
    wrong_declare_penalty: float = -0.02
    shaping_coef: float = 0.0            # 0 = off (decision 2026-12-06)
    shaping_scale_um: float = 10.0
    # True: ANY declare ends the episode, right or wrong (one-shot evals: the
    # agent commits once). False: only a correct declare ends it (RL training).
    declare_terminates: bool = False


def _pos_nm(obs) -> np.ndarray:
    return np.asarray(obs["position"], float) * VOXEL_NM


def _declared(action) -> bool:
    return bool(int(action.get("declare", 0))) if hasattr(action, "get") else False


def make_search_termination_factory(index: TargetIndex, cfg: SearchRewardConfig) -> Callable:
    eps = cfg.eps_um * 1000.0

    def factory(task_info: dict[str, Any]):
        def terminated_fn(obs, action, prev_obs) -> bool:
            return _declared(action) and (cfg.declare_terminates or index.nearest(_pos_nm(obs))[0] <= eps)
        return terminated_fn
    return factory


def make_search_reward_factory(index: TargetIndex, cfg: SearchRewardConfig) -> Callable:
    eps, scale = cfg.eps_um * 1000.0, cfg.shaping_scale_um * 1000.0

    def potential(obs) -> float:
        d, _ = index.nearest(_pos_nm(obs))
        return cfg.shaping_coef / (1.0 + d / scale)

    def factory(task_info: dict[str, Any]):
        def reward_fn(obs, action, prev_obs, terminated: bool) -> float:
            r = 0.0
            if terminated and (not cfg.declare_terminates or index.nearest(_pos_nm(obs))[0] <= eps):
                return cfg.success
            if _declared(action):
                r += cfg.wrong_declare_penalty
            if cfg.shaping_coef and prev_obs is not None:
                r += potential(obs) - potential(prev_obs)
            return r
        return reward_fn
    return factory


# --------------------------------------------------------------------------
# spawns
# --------------------------------------------------------------------------

def _random_quaternion(rng) -> list[float]:
    u1, u2, u3 = (float(x) for x in rng.random(3))
    return [math.sqrt(1 - u1) * math.sin(2 * math.pi * u2), math.sqrt(1 - u1) * math.cos(2 * math.pi * u2),
            math.sqrt(u1) * math.sin(2 * math.pi * u3), math.sqrt(u1) * math.cos(2 * math.pi * u3)]


class FlipSearchProvider:
    """StateProvider: spawns weighted toward the phase's flipped sites.

    near spawn  (prob 1 - uniform_frac): a random target site, offset by a
                distance ~ Exponential(near_scale_um) in [min_um, max_um] in a
                random direction -- spawn density falls with distance.
    uniform     (prob uniform_frac): a random node of a random neuron (the
                skeleton parquet), i.e. uniform over neuron arbors.
    uniform_frac may anneal start -> end over `anneal_steps` global steps
    (progress file, as FlywireSkeletonProvider's curriculum). Spawns within
    eps of any target are rejected; near spawns closer than min_um to ANY
    target point (not just the anchor's centre) are redrawn, so min_um is the
    real starting distance. No segment starts selected (2D show-all).
    """

    def __init__(self, sites, index: TargetIndex, skeleton_provider=None, *, near_scale_um=10.0,
                 min_um=4.0, max_um=60.0, uniform_frac_start=0.0, uniform_frac_end=0.0,
                 anneal_steps=0, progress_path=None, eps_um=1.0,
                 projection_scale_range=(4000.0, 20000.0), cross_section_scale=1.0):
        self.sites, self.index, self.skel = sites, index, skeleton_provider
        self.ctr = np.stack([sites["cx"], sites["cy"], sites["cz"]], 1).astype(float) if len(sites) else None
        self.near_scale, self.min_d, self.max_d = near_scale_um * 1000, min_um * 1000, max_um * 1000
        self.u0, self.u1, self.anneal = float(uniform_frac_start), float(uniform_frac_end), int(anneal_steps)
        self.progress_path, self.eps = progress_path, eps_um * 1000
        self.psr, self.xs = projection_scale_range, float(cross_section_scale)
        self._progress = (0.0, None)

    def _uniform_frac(self) -> float:
        if not self.anneal or not self.progress_path:
            return self.u0
        now = time.monotonic()
        if now - self._progress[0] > 20.0:
            try:
                with open(self.progress_path) as f:
                    self._progress = (now, json.load(f).get("total_steps"))
            except Exception:  # noqa: BLE001 — no progress yet: start of training
                self._progress = (now, 0)
        frac = min(1.0, float(self._progress[1] or 0) / self.anneal)
        return self.u0 + (self.u1 - self.u0) * frac

    def _near(self, rng) -> tuple[np.ndarray, dict]:
        # crowded anchors (other sites within ~min_um all round) can reject
        # every offset: redraw the anchor rather than spawn inside min_um
        for _ in range(20):
            i = int(rng.integers(len(self.ctr)))
            for _ in range(50):
                d = float(np.clip(rng.exponential(self.near_scale), self.min_d, self.max_d))
                v = rng.normal(size=3); v /= np.linalg.norm(v)
                p = self.ctr[i] + d * v
                if self.index.nearest(p)[0] >= max(self.min_d, self.eps):
                    return p, {"spawn": "near", "anchor_site": int(self.sites["site_id"].iloc[i]),
                               "anchor_um": d / 1000}
        return p, {"spawn": "near", "anchor_site": int(self.sites["site_id"].iloc[i]), "anchor_um": d / 1000}

    def _uniform(self, rng) -> tuple[np.ndarray, dict]:
        for _ in range(50):
            st, _ = self.skel(rng, None)
            p = np.asarray(st["position"], float) * VOXEL_NM
            if self.index.nearest(p)[0] > self.eps:
                return p, {"spawn": "uniform"}
        return p, {"spawn": "uniform"}

    def __call__(self, rng: np.random.Generator, options: dict[str, Any] | None):
        options = options or {}
        if "state" in options:          # explicit state (eval pools)
            return options["state"], {"spawn": "explicit"}
        use_uniform = self.skel is not None and rng.random() < self._uniform_frac()
        p, info = self._uniform(rng) if (use_uniform or self.ctr is None) else self._near(rng)
        lo, hi = self.psr
        state = {"position": (p / VOXEL_NM).tolist(), "projectionOrientation": _random_quaternion(rng),
                 "projectionScale": float(np.exp(rng.uniform(np.log(lo), np.log(hi)))),
                 "crossSectionScale": self.xs, "segments": []}
        d, _ = self.index.nearest(p)
        info["nearest_target_um"] = d / 1000
        return state, info

    def task_info_from_state(self, state) -> dict[str, Any]:
        p = np.asarray(state["position"], float) * VOXEL_NM
        return {"spawn": "explicit", "nearest_target_um": self.index.nearest(p)[0] / 1000}


# --------------------------------------------------------------------------
# task factory (cfg: task.factory: "ngllib_agent.search:flip_search_task")
# --------------------------------------------------------------------------

def flip_search_task(cfg, *, manifest=None):
    from .tasks import TaskComponents
    sc, rc, ec = cfg["search"], cfg.get("reward", {}), cfg.get("env", {})
    sites, pts, _ = load_targets(sc["sites"], sc.get("gate"), sc["phase"])
    index = TargetIndex(pts)
    rcfg = SearchRewardConfig(eps_um=float(rc.get("eps_um", 1.0)), success=float(rc.get("success", 1.0)),
                              wrong_declare_penalty=float(rc.get("wrong_declare_penalty", -0.02)),
                              shaping_coef=float(rc.get("shaping_coef", 0.0)),
                              shaping_scale_um=float(rc.get("shaping_scale_um", 10.0)),
                              declare_terminates=bool(rc.get("declare_terminates", False)))
    skel = None
    if ec.get("parquet_path"):
        from .providers import FlywireSkeletonProvider
        skel = FlywireSkeletonProvider(ec["parquet_path"])
    sp = sc.get("spawn", {})
    provider = FlipSearchProvider(
        sites, index, skel, near_scale_um=float(sp.get("near_scale_um", 10.0)),
        min_um=float(sp.get("min_um", 4.0)), max_um=float(sp.get("max_um", 60.0)),
        uniform_frac_start=float(sp.get("uniform_frac_start", 0.0)),
        uniform_frac_end=float(sp.get("uniform_frac_end", 0.0)),
        anneal_steps=int(sp.get("anneal_steps", 0)),
        # same progress file as the skeleton curriculum (set by train/evaluate)
        progress_path=sp.get("progress_path") or os.environ.get("CURRICULUM_PROGRESS_FILE"),
        eps_um=rcfg.eps_um,
        projection_scale_range=tuple(sp.get("projection_scale_range", (4000.0, 20000.0))),
        cross_section_scale=float(sp.get("cross_section_scale", 1.0)))
    return TaskComponents(reset_state_provider=provider,
                          reward_factory=make_search_reward_factory(index, rcfg),
                          termination_factory=make_search_termination_factory(index, rcfg))
