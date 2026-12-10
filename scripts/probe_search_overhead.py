"""Per-process memory and per-step CPU the error bank adds to the search env.

Measures, on the real bank (CPU only, light -- login node is fine):
  1. the flip table as each EMTiles loads it (flip/allow arrays + the Python
     pairs dict): load time and RSS growth -- one copy per fetch worker and
     per runner's pick EMTiles;
  2. the agent's targets (site table + KD-tree): load/build time, RSS, query cost;
  3. per label tile at the default pane (450x433 at 16 nm) over real sites:
     read m783 (always), read m630 (flip only), compose_flip, compose_pairs.

    PYTHONPATH=<ngllib>/src:src python scripts/probe_search_overhead.py --bank <local_bank> --n 20
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd


def rss_mb() -> float:
    with open(f"/proc/{os.getpid()}/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024
    return float("nan")


def timed(fn, *a):
    t = time.perf_counter(); r = fn(*a); return r, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="/scratch/kp0374/search_bank_v630_exact/local_bank")
    ap.add_argument("--phase", default="train")
    ap.add_argument("--n", type=int, default=20, help="sites for the tile timing")
    args = ap.parse_args()
    table = f"{args.bank}/{args.phase}_gated.npz"

    from ngllib.simulator.em import compose_flip, compose_pairs, load_flip_pairs, load_flip_table
    with np.load(table) as z:
        print("TABLE", os.path.getsize(table) >> 20, "MB on disk;",
              {k: int(z[k].size) for k in z.files}, flush=True)
    m0 = rss_mb()
    (flip, allow), t = timed(load_flip_table, table)
    m1 = rss_mb()
    pairs, t2 = timed(load_flip_pairs, table)
    m2 = rss_mb()
    print(f"FLIP_TABLE flip={len(flip)} allow={len(allow)}: {t:.2f}s +{m1 - m0:.0f} MB | "
          f"pairs dict n={len(pairs)}: {t2:.2f}s +{m2 - m1:.0f} MB", flush=True)

    from ngllib_agent.search import TargetIndex, load_targets
    m3 = rss_mb()
    (sites, pts, owner), tl = timed(load_targets, f"{args.bank}/local_sites.parquet",
                                   f"{args.bank}/final_{args.phase}.parquet", args.phase)
    m4 = rss_mb()
    idx, t2 = timed(TargetIndex, pts)
    m5 = rss_mb()
    q = pts[np.random.default_rng(0).integers(len(pts), size=2000)] + 5000.0
    t = time.perf_counter()
    for p in q:
        idx.nearest(p)
    tq = (time.perf_counter() - t) / len(q)
    print(f"TARGETS sites={len(sites)} points={len(pts)}: load {tl:.2f}s +{m4 - m3:.0f} MB | "
          f"KD-tree {t2:.2f}s +{m5 - m4:.0f} MB | nearest() {tq * 1e6:.0f} us/call", flush=True)

    from ngllib.dataset import DatasetSpec, default_start_url
    from ngllib.simulator.em import EMTiles, Source
    import dataclasses
    ds = dataclasses.replace(DatasetSpec.from_start_url(default_start_url()),
                             flip_seg_url="precomputed://gs://flywire_v141_m630", flip_table=table)
    em = EMTiles(Source(ds))
    nx, ny = 450, 433
    rows = sites.sample(n=min(args.n, len(sites)), random_state=0)
    tt = {"read_m783": [], "read_m630": [], "compose_flip": [], "compose_pairs": [], "n_uniq": []}
    for i, s in enumerate(rows.itertuples()):
        c = np.asarray(json.loads(s.points_nm), float).reshape(-1, 3).mean(0)
        sl = np.s_[int(c[0] / 16) - nx // 2:int(c[0] / 16) + nx // 2,
                   int(c[1] / 16) - ny // 2:int(c[1] / 16) + ny // 2, int(c[2] / 40):int(c[2] / 40) + 1]
        vol = em._seg_vol(16.0)
        new, a = timed(em._read, vol, sl)
        old, b = timed(em._read, em._seg_vol(16.0, "flip"), sl)
        _, cf = timed(compose_flip, new, old, flip, allow, vol.mip == 0)
        _, cp = timed(compose_pairs, new, old, pairs)
        if i:   # first site warms the handles (info files, first chunks)
            tt["read_m783"].append(a); tt["read_m630"].append(b)
            tt["compose_flip"].append(cf); tt["compose_pairs"].append(cp)
            tt["n_uniq"].append(len(np.unique(np.stack([old.ravel(), new.ravel()], 1), axis=0)))
    print("TILE ms (median / p90 over cold sites):", {k: (round(float(np.median(v)) * (1 if k == "n_uniq" else 1e3), 1),
          round(float(np.percentile(v, 90)) * (1 if k == "n_uniq" else 1e3), 1)) for k, v in tt.items()}, flush=True)
    # warm repeat: the same tile again (chunk LRU hit) -- the per-step steady state
    t = time.perf_counter(); new = em._read(vol, sl); a = time.perf_counter() - t
    t = time.perf_counter(); old = em._read(em._seg_vol(16.0, "flip"), sl); b = time.perf_counter() - t
    print(f"TILE warm ms: read_m783 {a * 1e3:.1f} read_m630 {b * 1e3:.1f}", flush=True)
    print(f"RSS end {rss_mb():.0f} MB", flush=True)
    print("PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
