"""Final local-flip tables: only ACCEPTED sites are flipped.

build_local_bank.py writes <phase>.npz over every usable site. A site is
accepted when
  * the CPU gate (ngllib scripts/gate_local_flips.py) found its change fully
    explained and no read error, and it is TARGETED -- an edit-point voxel
    flips -- or, with --near-nm, its own changed pixels come within that
    distance of an edit point (clicks often land on a membrane);
  * with --vis, it is VISIBLE: at least --min-own-px own changed pixels on its
    best section at training resolution (ngllib scripts/measure_flip_visibility.py;
    196 = one DINO patch at the default zoom, user decision 2026-12-07).
Rejected sites must not be drawn either -- they would be visible errors that
pay no reward. Writes

  <bank>/final_<phase>.parquet    site_id, passes (+ the inputs) -- the search
                                  task's `search.gate` (targets == drawn sites)
  <bank>/<phase>_gated.npz        rules + mesh specs of the accepted sites
  <bank>/meshes_<phase>_gated/    hard links to an existing mesh with the SAME
                                  spec (base, add, sub): meshes_<phase>/ of this
                                  bank and every --reuse TABLE:DIR; the rest is
                                  left for ngllib scripts/assemble_flip_meshes.py
                                  (resumable: it skips existing files).

    python scripts/finalize_local_bank.py --bank <local_bank dir> \
        [--vis '<bank>/vis_{phase}_*.parquet' --min-own-px 196] [--near-nm 500] \
        [--reuse <other>/train_gated.npz:<other>/meshes_train_gated ...]
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from build_local_bank import write_phase_table  # noqa: E402


def specs(path):
    z = np.load(path)
    lab, base = z["mesh_label"], z["mesh_base"]
    ao, al, so, sl = z["add_offsets"], z["add_l2"], z["sub_offsets"], z["sub_l2"]
    return {int(lab[i]): (int(base[i]), tuple(al[ao[i]:ao[i + 1]].tolist()), tuple(sl[so[i]:so[i + 1]].tolist()))
            for i in range(len(lab))}


def accept(gate: pd.DataFrame, vis: pd.DataFrame | None, near_nm, min_own_px) -> pd.DataFrame:
    g = gate.copy()
    clean = (g["explained"].fillna(1.0) >= 1.0) & g["error"].isna()
    if vis is not None:
        vis = vis.assign(**{c: np.nan for c in ("own_px_max", "own_dist_nm") if c not in vis})
        g = g.merge(vis[["site_id", "own_px_max", "own_dist_nm"]], on="site_id", how="left")
    targeted = g["targeted"].astype(bool)
    if near_nm is not None:
        targeted = targeted | (g["own_dist_nm"] <= near_nm)
    g["passes"] = clean & targeted
    if vis is not None:
        g["passes"] &= g["own_px_max"].fillna(0) >= min_own_px
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--phases", default="train,eval")
    ap.add_argument("--vis", help="glob of visibility parquets; {phase} is substituted")
    ap.add_argument("--min-own-px", type=int, default=196)
    ap.add_argument("--near-nm", type=float, default=None,
                    help="also accept untargeted sites whose own pixels are this close to an edit point")
    ap.add_argument("--reuse", action="append", default=[], help="TABLE.npz:MESH_DIR with prebuilt meshes")
    args = ap.parse_args()
    if args.near_nm is not None and not args.vis:
        ap.error("--near-nm needs --vis (own_dist_nm)")
    sites = pd.read_parquet(os.path.join(args.bank, "local_sites.parquet"))
    for phase in args.phases.split(","):
        gate = pd.read_parquet(os.path.join(args.bank, f"gate_{phase}.parquet"))
        if "error" not in gate:
            gate["error"] = None
        vis = None
        if args.vis:
            files = sorted(glob.glob(args.vis.format(phase=phase)))
            vis = pd.concat([pd.read_parquet(f) for f in files]).drop_duplicates("site_id")
            print(f"[final] {phase}: visibility from {len(files)} files, {len(vis)} sites", flush=True)
        verdict = accept(gate, vis, args.near_nm, args.min_own_px)
        verdict.to_parquet(os.path.join(args.bank, f"final_{phase}.parquet"), index=False)
        ok = set(verdict.loc[verdict["passes"], "site_id"])
        g = sites[sites[f"in_{phase}"].astype(bool) & sites["site_id"].isin(ok)]
        out = os.path.join(args.bank, f"{phase}_gated.npz")
        keep = write_phase_table(g, out)
        assert len(keep) == len(g), "in_<phase> already holds one site per atom"
        new = specs(out)
        sources = [(os.path.join(args.bank, f"{phase}.npz"), os.path.join(args.bank, f"meshes_{phase}"))]
        sources += [tuple(r.rsplit(":", 1)) for r in args.reuse]
        have = {}
        for table, mdir in sources:
            if os.path.exists(table) and os.path.isdir(mdir):
                for lab, spec in specs(table).items():
                    have.setdefault((lab, spec), os.path.join(mdir, f"{lab}.npz"))
        dst = os.path.join(args.bank, f"meshes_{phase}_gated")
        os.makedirs(dst, exist_ok=True)
        linked = todo = 0
        for lab, spec in new.items():
            target = os.path.join(dst, f"{lab}.npz")
            src = have.get((lab, spec))
            if os.path.exists(target):
                linked += 1
            elif src and os.path.exists(src):
                os.link(src, target); linked += 1
            else:
                todo += 1
        n_in = int(sites[f"in_{phase}"].sum())
        print(f"[final] {phase}: {len(g)}/{n_in} sites accepted -> {out}; {len(new)} drawn labels: "
              f"{linked} meshes linked, {todo} to assemble", flush=True)
        if vis is not None:
            gp = verdict[verdict["error"].isna()]
            print(f"[final] {phase}: clean {int(((gp['explained'].fillna(1) >= 1)).sum())}, targeted "
                  f"{int(gp['targeted'].sum())}, visible>={args.min_own_px} "
                  f"{int((gp['own_px_max'].fillna(0) >= args.min_own_px).sum())}; merge/split accepted "
                  f"{g['kind'].value_counts().to_dict()}", flush=True)
    print("FINAL_DONE", flush=True)


if __name__ == "__main__":
    main()
