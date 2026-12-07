"""Eval bias of a local-flip bank vs all errors present at v630.

Same statistics as check_flip_coverage.py's bias section (merge share, edits
in the error's unit, recorded edit points within 10 um), for:
  all_present_v630   every non-absent site in the bank
  whole_unit_eval    the whole-unit flip eval targets (the earlier table)
  local_eval_gated   local-flip eval sites that pass the CPU gate

    python scripts/local_bias.py --bank <bank> --local <local_bank_dir> --gate <eval_gate.parquet>
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd


def main():
    from scipy.spatial import cKDTree

    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--local", required=True)
    ap.add_argument("--gate", required=True)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    sites = pd.read_parquet(f"{args.bank}/sites.parquet")
    units = pd.read_parquet(f"{args.bank}/units.parquet")[["unit_id", "n_ops"]].rename(columns={"n_ops": "unit_ops"})
    s = sites.merge(units, on="unit_id")
    pts = np.concatenate([np.array(json.loads(p), float) for p in sites["points_nm"]])
    tree = cKDTree(pts)
    local = pd.read_parquet(f"{args.local}/local_sites.parquet")
    gate = pd.read_parquet(args.gate)
    ok_ids = set(gate.loc[gate["passes"].astype(bool), "site_id"])
    groups = {
        "all_present_v630": s[s["status"] != "absent"],
        "whole_unit_eval": s[(s["status"] == "evident") & s["flip_eligible"].astype(bool) & (s["split"] == "eval")],
        "local_eval_gated": s[s["site_id"].isin(ok_ids)],
    }
    for name, df in groups.items():
        sub = df.sample(min(2000, len(df)), random_state=args.seed)
        d = np.array([len(tree.query_ball_point([r.cx, r.cy, r.cz], 10_000)) for r in sub.itertuples()])
        print(f"BIAS {name:18s} n={len(df):6d} merge={float((df['kind'] == 'merge').mean()):.2f} "
              f"unit_ops_median={float(df['unit_ops'].median()):.0f} p90={float(df['unit_ops'].quantile(.9)):.0f} "
              f"giant_share={float((df['unit_ops'] >= 1000).mean()):.2f} "
              f"pts_within_10um_median={float(np.median(d)):.0f} p90={float(np.quantile(d, .9)):.0f}", flush=True)


if __name__ == "__main__":
    main()
