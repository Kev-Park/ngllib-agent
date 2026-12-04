"""Export per-phase flip tables (.npz) for the simulator's error/fixed flip.

ngllib (`search-env`) draws a voxel in its v630 state when its m783 segment is
in the table's `flip` set (simulator.em.compose_flip). One table per phase:

  train.npz   flip = train-split flip-eligible units' v783 objects
              (+ selected giant-unit groups, if --recovery is given)
  eval.npz    the same for the eval split

`allow` (the coarse-mip rule) = the flipped objects' v630 segments: every edit
supervoxel's root at BOTH ends of the uncertain v630 window, restricted to
supervoxels now in a flipped object, so the exact v630 date cannot drop one.

    uv run --no-sync python scripts/export_flip_tables.py \
        --bank /scratch/kp0374/search_bank_v630_sv3d --store /scratch/kp0374/flywire_edit_store \
        [--recovery <bank>/giant_recovery] --out <bank>/flip_tables
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

T_LO = "2023-03-16T07:46:47Z"
T_HI = "2023-03-31T00:11:28Z"


def roots(cg, svs: np.ndarray, ts) -> dict[int, int]:
    out = {}
    for i in range(0, len(svs), 50_000):
        part = svs[i:i + 50_000]
        for k in range(5):
            try:
                r = cg.get_roots(part) if ts is None else cg.get_roots(part, timestamp=ts)
                break
            except Exception:  # noqa: BLE001 — transient server errors; back off
                if k == 4:
                    raise
                time.sleep(2 ** k)
        out.update(zip(part.tolist(), np.asarray(r).tolist()))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--store", action="append", required=True)
    ap.add_argument("--recovery", default=None, help="recover_giant_units.py output dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--datastack", default="flywire_fafb_public")
    args = ap.parse_args()
    out = args.out or os.path.join(args.bank, "flip_tables")
    os.makedirs(out, exist_ok=True)

    from caveclient import CAVEclient
    cg = CAVEclient(args.datastack).chunkedgraph

    units = pd.read_parquet(os.path.join(args.bank, "units.parquet"))
    sites = pd.read_parquet(os.path.join(args.bank, "sites.parquet"))
    elig = units[units["flip_eligible"].astype(bool)]
    flip = {s: {int(r) for v in elig.loc[elig["split"] == s, "v783_roots"] for r in json.loads(v)}
            for s in ("train", "eval")}
    n_units = {s: int((elig["split"] == s).sum()) for s in ("train", "eval")}
    groups = None
    if args.recovery:
        g = pd.read_parquet(os.path.join(args.recovery, "groups.parquet"))
        groups = g[g["selected"].astype(bool)]
        for s in ("train", "eval"):
            flip[s] |= {int(x) for x in groups.loc[groups["split"] == s, "group"]}

    # edit supervoxels of every unit that has something flipped
    flipped_units = set(elig["unit_id"]) | (set(groups["unit_id"]) if groups is not None else set())
    op_ids = sorted({int(o) for u, s in zip(sites["unit_id"], sites["op_ids"]) if u in flipped_units
                     for o in json.loads(s)})
    svs = set()
    for st in args.store:
        tab = ds.dataset(os.path.join(st, "ops"), format="parquet").to_table(
            columns=["added_edges", "removed_edges"], filter=ds.field("operation_id").isin(op_ids))
        for a, r in zip(tab.column("added_edges").to_pylist(), tab.column("removed_edges").to_pylist()):
            for col in (a, r):
                if col and col != "null":
                    svs.update(int(x) for p in json.loads(col) for x in p)
    svs = np.array(sorted(svs), dtype=np.uint64)
    print(f"[flip] edit supervoxels {len(svs)}", flush=True)
    r_now = roots(cg, svs, None)
    r_lo = roots(cg, svs, pd.Timestamp(T_LO).to_pydatetime())
    r_hi = roots(cg, svs, pd.Timestamp(T_HI).to_pydatetime())

    for s in ("train", "eval"):
        allow = {r for sv in svs.tolist() if r_now.get(sv) in flip[s]
                 for r in (r_lo.get(sv), r_hi.get(sv)) if r}
        path = os.path.join(out, f"{s}.npz")
        np.savez(path, flip=np.array(sorted(flip[s]), np.uint64), allow=np.array(sorted(allow), np.uint64))
        n_groups = 0 if groups is None else int((groups["split"] == s).sum())
        print(f"[flip] {s}: flip {len(flip[s])} segments ({n_units[s]} units + {n_groups} "
              f"giant-unit groups), allow {len(allow)} -> {path}", flush=True)
    json.dump({"bank": args.bank, "recovery": args.recovery, "t_lo": T_LO, "t_hi": T_HI,
               "built": pd.Timestamp.now(tz="UTC").isoformat()},
              open(os.path.join(out, "meta.json"), "w"), indent=2)
    print("FLIP_EXPORT_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
