"""Sanity loop for the error-search task (GPU node; smoke, not training).

Builds the real env from a config (+ --set overrides, as train.py), then:
  1. random steps with the declare verb mixed in -- rewards / terminations /
     spawn info printed;
  2. ORACLE: reset exactly on a target site's edit point and declare -> must
     terminate with the success reward; reset 20 um away and declare -> must
     not terminate and must pay the wrong-declare penalty.

    python scripts/sanity_flip_search.py --config configs/native_flip_search.yaml --set search.phase=eval ...
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--steps", type=int, default=30)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    for o in args.set:
        k, _, v = o.partition("=")
        node = cfg
        for p in k.split(".")[:-1]:
            node = node.setdefault(p, {})
        node[k.split(".")[-1]] = yaml.safe_load(v)

    from ngllib_agent.env_build import build_env
    from ngllib_agent.search import VOXEL_NM, load_targets
    env = build_env(cfg)
    n_verbs = int(cfg["action"]["verbs"])
    rng = np.random.default_rng(0)
    obs, info = env.reset(seed=0)
    print("RESET", json.dumps(info.get("task_info", {})), flush=True)
    declares = 0
    for t in range(args.steps):
        a = env.action_space.sample()
        if t % 5 == 4:
            a[0] = n_verbs - 1                    # declare
            declares += 1
        obs, r, term, trunc, info = env.step(a)
        print(f"STEP {t} verb={int(a[0])} reward={r:+.3f} term={term} trunc={trunc}", flush=True)
        if term or trunc:
            obs, info = env.reset()
    print(f"RANDOM declares={declares}", flush=True)

    sites, pts, owner = load_targets(cfg["search"]["sites"], cfg["search"].get("gate"), cfg["search"]["phase"])
    p = pts[int(rng.integers(len(pts)))]
    base = {"projectionOrientation": [0, 0, 0, 1], "projectionScale": 8000.0, "crossSectionScale": 1.0,
            "segments": []}
    declare = env.action_space.sample(); declare[0] = n_verbs - 1
    # "away": >= 2x eps from EVERY target (dense banks put other targets within
    # eps of a fixed offset), searched over random directions at 20 um
    from scipy.spatial import cKDTree
    tree, eps = cKDTree(pts), float(cfg.get("reward", {}).get("eps_um", 1.0)) * 1000.0
    away = None
    for _ in range(500):
        v = rng.normal(size=3); q = p + 20_000.0 * v / np.linalg.norm(v)
        if tree.query(q)[0] >= 2 * eps:
            away = q; break
    print(f"ORACLE away point: {'found' if away is not None else 'NONE within 500 tries (bank too dense)'}", flush=True)
    checks = [("ON_TARGET", p, True)] + ([("20UM_AWAY", away, False)] if away is not None else [])
    for label, pos, want_term in checks:
        env.reset(options={"state": {**base, "position": (p if want_term else pos) / VOXEL_NM}})
        _, r, term, _, _ = env.step(declare)
        ok = bool(term) == want_term and (r == 1.0 if want_term else r < 0)
        print(f"ORACLE {label}: term={term} reward={r:+.3f} -> {'PASS' if ok else 'FAIL'}", flush=True)
    env.close()
    print("SANITY_DONE", flush=True)


if __name__ == "__main__":
    main()
