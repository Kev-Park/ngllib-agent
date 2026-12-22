"""Sanity loop for the error-search task (GPU node; smoke, not training).

Builds the real env from a config (+ --set overrides, as train.py), then:
  1. random steps with the declare verb mixed in -- rewards / terminations /
     spawn info printed;
  2. ORACLE over --oracle-n random target points: declare exactly on the
     point, and at 0.9 eps -> must terminate with the success reward; declare
     at 1.1 eps and ~20 um away (each >= 1.1 eps / 2 eps from EVERY target)
     -> must not terminate and must pay the wrong-declare penalty;
  3. SPAWNS over --spawn-n default resets: near spawns >= min_um, uniform
     spawns > eps from every target.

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
    ap.add_argument("--oracle-n", type=int, default=1)
    ap.add_argument("--spawn-n", type=int, default=0)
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
            a[0] = 5                              # declare (verb 5 whatever comes after it)
            declares += 1
        obs, r, term, trunc, info = env.step(a)
        print(f"STEP {t} verb={int(a[0])} reward={r:+.3f} term={term} trunc={trunc}", flush=True)
        if term or trunc:
            obs, info = env.reset()
    print(f"RANDOM declares={declares}", flush=True)

    import time
    from scipy.spatial import cKDTree
    sites, pts, owner = load_targets(cfg["search"]["sites"], cfg["search"].get("gate"), cfg["search"]["phase"])
    tree, eps = cKDTree(pts), float(cfg.get("reward", {}).get("eps_um", 1.0)) * 1000.0
    print(f"BANK phase={cfg['search']['phase']} sites={len(sites)} points={len(pts)} eps_nm={eps:.0f}", flush=True)
    base = {"projectionOrientation": [0, 0, 0, 1], "projectionScale": 8000.0, "crossSectionScale": 1.0,
            "segments": []}
    declare = env.action_space.sample(); declare[0] = 5

    def offset(p, dist, clearance):
        """point at `dist` from p, >= clearance from EVERY target (dense banks)"""
        for _ in range(200):
            v = rng.normal(size=3); q = p + dist * v / np.linalg.norm(v)
            if tree.query(q)[0] >= clearance:
                return q
        return None

    counts, fails, t0 = {}, [], time.time()
    for k in range(args.oracle_n):
        idx = int(rng.integers(len(pts))); p = pts[idx]
        sid = int(sites["site_id"].iloc[int(owner[idx])]) if owner is not None else idx
        checks = [("ON_TARGET", p, True), ("IN_0.9EPS", offset(p, 0.9 * eps, 0.0), True),
                  ("OUT_1.1EPS", offset(p, 1.1 * eps, 1.1 * eps), False),
                  ("AWAY_20UM", offset(p, 20_000.0, 2 * eps), False)]
        for label, pos, want_term in checks:
            c = counts.setdefault(label, [0, 0, 0])          # pass, fail, skipped (no clear point)
            if pos is None:
                c[2] += 1; continue
            env.reset(options={"state": {**base, "position": (pos / VOXEL_NM).tolist()}})
            _, r, term, _, _ = env.step(declare)
            ok = bool(term) == want_term and (r == 1.0 if want_term else r < 0)
            c[0 if ok else 1] += 1
            if not ok:
                fails.append((label, sid, float(tree.query(pos)[0]), bool(term), float(r)))
                print(f"ORACLE_FAIL {label} site={sid} nearest_nm={tree.query(pos)[0]:.0f} term={term} r={r:+.3f}", flush=True)
        if (k + 1) % 50 == 0:
            print(f"ORACLE progress {k + 1}/{args.oracle_n} {time.time() - t0:.0f}s", flush=True)
    for label, (ok, bad, skip) in counts.items():
        print(f"ORACLE {label}: pass={ok} fail={bad} skipped={skip} -> {'PASS' if bad == 0 and ok > 0 else 'FAIL'}", flush=True)

    if args.spawn_n:
        min_um = float(cfg["search"].get("spawn", {}).get("min_um", 4.0))
        kinds, bad, near_d = {}, 0, []
        for k in range(args.spawn_n):
            _, info = env.reset()
            ti = info.get("task_info", {})
            kind, d = ti.get("spawn"), float(ti.get("nearest_target_um", -1))
            kinds[kind] = kinds.get(kind, 0) + 1
            lim = min_um if kind == "near" else eps / 1000
            if d < lim:
                bad += 1
                print(f"SPAWN_FAIL kind={kind} nearest_um={d:.2f} < {lim}", flush=True)
            if kind == "near":
                near_d.append(d)
        q = np.percentile(near_d, [0, 50, 90, 100]) if near_d else []
        print(f"SPAWNS n={args.spawn_n} kinds={kinds} near_um[min,med,p90,max]={np.round(q, 1).tolist()} "
              f"bad={bad} -> {'PASS' if bad == 0 else 'FAIL'}", flush=True)
    env.close()
    print("SANITY_DONE", flush=True)


if __name__ == "__main__":
    main()
