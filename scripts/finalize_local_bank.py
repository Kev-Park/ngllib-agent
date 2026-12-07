"""Final local-flip tables: only GATE-PASSING sites are flipped.

build_local_bank.py writes <phase>.npz over every usable site; the CPU gate
(ngllib scripts/gate_local_flips.py) then drops sites whose edit point does not
flip or whose change is not fully explained. Those sites must not be drawn
either -- they would be visible errors that pay no reward. This rewrites

  <bank>/<phase>_gated.npz        rules + mesh specs from the passing sites
  <bank>/meshes_<phase>_gated/    hard links to meshes_<phase>/ for every label
                                  whose spec (base, add, sub) is unchanged;
                                  changed labels are left for
                                  ngllib scripts/assemble_flip_meshes.py
                                  (resumable: it skips existing files).

The search task's targets (ngllib_agent.search.load_targets: in_<phase> &
gate passes) are exactly the sites of the gated table.

    python scripts/finalize_local_bank.py --bank <local_bank dir>
"""

from __future__ import annotations

import argparse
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--phases", default="train,eval")
    args = ap.parse_args()
    sites = pd.read_parquet(os.path.join(args.bank, "local_sites.parquet"))
    for phase in args.phases.split(","):
        gate = pd.read_parquet(os.path.join(args.bank, f"gate_{phase}.parquet"))
        ok = set(gate.loc[gate["passes"].astype(bool), "site_id"])
        g = sites[sites[f"in_{phase}"].astype(bool) & sites["site_id"].isin(ok)]
        out = os.path.join(args.bank, f"{phase}_gated.npz")
        keep = write_phase_table(g, out)
        assert len(keep) == len(g), "in_<phase> already holds one site per atom"
        old, new = specs(os.path.join(args.bank, f"{phase}.npz")), specs(out)
        src, dst = os.path.join(args.bank, f"meshes_{phase}"), os.path.join(args.bank, f"meshes_{phase}_gated")
        os.makedirs(dst, exist_ok=True)
        linked = changed = missing = 0
        for lab, spec in new.items():
            name = f"{lab}.npz"
            if os.path.exists(os.path.join(dst, name)):
                linked += 1
            elif old.get(lab) == spec and os.path.exists(os.path.join(src, name)):
                os.link(os.path.join(src, name), os.path.join(dst, name)); linked += 1
            elif old.get(lab) == spec:
                missing += 1
            else:
                changed += 1
        print(f"[final] {phase}: {len(g)}/{int(sites[f'in_{phase}'].sum())} sites pass the gate -> {out}; "
              f"{len(new)} drawn labels (was {len(old)}): {linked} meshes linked, {changed} changed "
              f"+ {missing} never built -> assemble", flush=True)
    print("FINAL_DONE", flush=True)


if __name__ == "__main__":
    main()
