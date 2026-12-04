"""Recover edits in giant units by flipping them partially (one v783 object at a time).

Giant units (cross-neuron chains, e.g. ~42k and ~18k edits) are never flipped
whole (`build_search_bank.py --max-unit-ops`). The composite rule keys on m783
objects, so every boundary it draws exists in v630 or v783; flipping a SUBSET
of a unit's v783 objects is therefore legal in 2D. What it costs: (1) a v630
object straddling the subset is drawn truncated, so its mesh must be clipped to
the drawn region (renderer: level-2 fragments / per-vertex test); (2) errors
crossing the subset boundary are hidden or half-shown.

Groups = single v783 objects of giant units. Each site touching a group is
render-checked under F = {that object}, reading the real m630 / m783 labels
(16 nm, a slab over the site's own sections):
  target    evident site (stability scoped to the GROUP, not the giant
            unit), visible change inside the group's region, edit
            points on the group                      -> rewarded
  blocking  non-absent site whose change is visible but is not a target
            (would show an unrewarded error)        -> group unusable
  hidden    otherwise
A group is usable with >=1 target and 0 blocking sites. Per unit, usable groups
are picked greedily (most targets first) so that no two selected groups share
a site: then each group's check stays valid when they are flipped together.

    uv run --no-sync python scripts/recover_giant_units.py \
        --bank /scratch/kp0374/search_bank_v630_sv3d --store /scratch/kp0374/flywire_edit_store
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--store", action="append", required=True)
    ap.add_argument("--out", default=None, help="default: <bank>/giant_recovery")
    ap.add_argument("--min-unit-ops", type=int, default=1001, help="units this large are recovered")
    ap.add_argument("--half-um", type=float, default=3.0)
    ap.add_argument("--radius-um", type=float, default=5.0, help="stability radius (as the bank)")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--datastack", default="flywire_fafb_public")
    args = ap.parse_args()
    out = args.out or os.path.join(args.bank, "giant_recovery")
    os.makedirs(out, exist_ok=True)

    from caveclient import CAVEclient
    from cloudvolume import CloudVolume
    cg = CAVEclient(args.datastack).chunkedgraph

    units = pd.read_parquet(os.path.join(args.bank, "units.parquet"))
    sites = pd.read_parquet(os.path.join(args.bank, "sites.parquet"))
    giant = units[units["n_ops"] >= args.min_unit_ops]
    gs = sites[sites["unit_id"].isin(set(giant["unit_id"])) & (sites["status"] != "absent")].copy()
    print(f"[recover] giant units {len(giant)} ({int(giant['n_ops'].sum())} ops); sites {len(gs)} "
          f"(evident {int((gs['status'] == 'evident').sum())})", flush=True)

    # ---- each site's v783 objects: latest roots of its edit supervoxels ----
    op_ids = sorted({int(o) for s in gs["op_ids"] for o in json.loads(s)})
    edges = {}
    for st in args.store:
        tab = ds.dataset(os.path.join(st, "ops"), format="parquet").to_table(
            columns=["operation_id", "added_edges", "removed_edges"],
            filter=ds.field("operation_id").isin(op_ids))
        for o, a, r in zip(tab.column("operation_id").to_pylist(), tab.column("added_edges").to_pylist(),
                           tab.column("removed_edges").to_pylist()):
            pairs = (json.loads(a) if a and a != "null" else []) + (json.loads(r) if r and r != "null" else [])
            edges[int(o)] = sorted({int(x) for p in pairs for x in p})
    svs = np.array(sorted({x for v in edges.values() for x in v}), dtype=np.uint64)
    now = {}
    for i in range(0, len(svs), 50_000):
        part = svs[i:i + 50_000]
        for k in range(5):
            try:
                now.update(zip(part.tolist(), np.asarray(cg.get_roots(part)).tolist()))
                break
            except Exception as e:  # noqa: BLE001 — transient server errors; back off
                if k == 4:
                    raise
                time.sleep(2 ** k)
    gs["v783_objs"] = [sorted({now[x] for o in json.loads(s) for x in edges.get(int(o), []) if now.get(x)})
                       for s in gs["op_ids"]]
    unit_of_obj = {}
    for u, objs in zip(gs["unit_id"], gs["v783_objs"]):
        for x in objs:
            unit_of_obj[x] = int(u)
    print(f"[recover] edit supervoxels {len(svs)}; candidate groups (v783 objects) {len(unit_of_obj)}", flush=True)

    # ---- evident status PER GROUP: stability scoped to the flip group --------
    # The bank scores stability against every same-UNIT edit; inside a giant
    # unit that is nearly every nearby edit (only ~7% of sites stayed evident).
    # Under a partial flip what the agent sees depends on the group's own
    # objects, so an earlier site breaks stability only if it touches the same
    # v783 object within --radius-um.
    r_nm = args.radius_um * 1000
    pts_of = {int(s): np.array(json.loads(p), float) for s, p in zip(gs["site_id"], gs["points_nm"])}
    tfix = dict(zip(gs["site_id"].astype(int), gs["t_fix_ms"].astype(int)))
    base_ok = {int(s): bool(p) and not bool(a) and bool(k)
               for s, p, a, k in zip(gs["site_id"], gs["present"], gs["ambiguous"], gs["kept"])}
    by_group = defaultdict(list)
    for s, objs in zip(gs["site_id"].astype(int), gs["v783_objs"]):
        for x in objs:
            by_group[x].append(s)
    evident_g: dict[tuple[int, int], bool] = {}
    for x, members in by_group.items():
        cells = defaultdict(list)
        for s in members:
            for c in {tuple(v) for v in (pts_of[s] // r_nm).astype(int)}:
                cells[c].append(s)
        for s in members:
            stable = True
            for q in pts_of[s]:
                c = (q // r_nm).astype(int)
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            for s2 in cells.get((c[0] + dx, c[1] + dy, c[2] + dz), ()):
                                if s2 != s and tfix[s2] < tfix[s] and \
                                        np.min(np.linalg.norm(pts_of[s2] - q, axis=1)) <= r_nm:
                                    stable = False
                                    break
                            if not stable: break
                        if not stable: break
                    if not stable: break
                if not stable: break
            evident_g[(s, x)] = base_ok[s] and stable
    n_ev = sum(evident_g.values())
    print(f"[recover] (site, group) pairs {len(evident_g)}; evident under group-scoped stability {n_ev}", flush=True)

    # ---- render check: one label read per site, evaluated for every group ----
    local = threading.local()

    def vols():
        if not hasattr(local, "v"):
            local.v = {v: CloudVolume(f"precomputed://gs://flywire_v141_m{v}", use_https=True,
                                      progress=False, mip=0, fill_missing=True) for v in (630, 783)}
        return local.v

    def check(r) -> list[dict]:
        res = []
        try:
            pts = np.array(json.loads(r.points_nm), float)
            ctr = pts[:, :2].mean(0); half = args.half_um * 1000
            lo = ((ctr - half) / 16).astype(int); n = int(2 * half / 16)
            zs = np.round(pts[:, 2] / 40).astype(int); z0 = int(np.median(zs))
            z_lo = max(int(zs.min()), z0 - 4); z_hi = min(int(zs.max()), z0 + 3)
            lab = {v: np.asarray(cv[lo[0]:lo[0] + n, lo[1]:lo[1] + n, z_lo:z_hi + 1])[..., 0]
                   for v, cv in vols().items()}
            for x in r.v783_objs:
                G = lab[783] == x
                pieces = set(np.unique(lab[630][G]).tolist()) - {0}
                visible = len(pieces) >= 2               # >=2 v630 pieces drawn inside one object
                hits = []
                for p, zp in zip(pts, zs):
                    px, py, k = int(p[0] / 16 - lo[0]), int(p[1] / 16 - lo[1]), int(zp - z_lo)
                    if 0 <= px < n and 0 <= py < n and 0 <= k < G.shape[2]:
                        hits.append(bool(G[max(0, px - 2):px + 3, max(0, py - 2):py + 3, k].any()))
                on = bool(hits) and float(np.mean(hits)) >= 0.5
                role = ("target" if evident_g.get((int(r.site_id), int(x))) and visible and on
                        else "blocking" if visible else "hidden")
                res.append({"site_id": int(r.site_id), "group": int(x), "role": role,
                            "visible": visible, "on_group": on})
        except Exception as e:  # noqa: BLE001 — unreadable window: treat as blocking (conservative)
            res = [{"site_id": int(r.site_id), "group": int(x), "role": "blocking", "visible": None,
                    "on_group": None, "error": str(e)[:100]} for x in r.v783_objs]
        return res

    rows, t0 = [], time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        for i, res in enumerate(ex.map(check, list(gs.itertuples()))):
            rows.extend(res)
            if (i + 1) % 2000 == 0:
                print(f"[recover] checked {i + 1}/{len(gs)} sites ({time.time() - t0:.0f}s)", flush=True)
    gsites = pd.DataFrame(rows)
    if "error" not in gsites:
        gsites["error"] = None

    # ---- usable groups, then a site-disjoint selection per unit --------------
    agg = gsites.groupby("group")["role"].agg(lambda s: (int((s == "target").sum()), int((s == "blocking").sum())))
    groups = pd.DataFrame({"group": agg.index, "n_targets": [a for a, _ in agg], "n_blocking": [b for _, b in agg]})
    groups["unit_id"] = groups["group"].map(unit_of_obj)
    groups["usable"] = (groups["n_targets"] > 0) & (groups["n_blocking"] == 0)
    sites_of = gsites.groupby("group")["site_id"].apply(set)
    selected = set()
    for u, g in groups[groups["usable"]].groupby("unit_id"):
        taken: set[int] = set()
        for x in g.sort_values("n_targets", ascending=False)["group"]:
            s = sites_of[x]
            if s & taken:
                continue
            selected.add(int(x)); taken |= s
    groups["selected"] = groups["group"].isin(selected)
    groups = groups.merge(units[["unit_id", "split"]], on="unit_id", how="left")
    gsites = gsites.merge(groups[["group", "selected", "split"]], on="group", how="left")

    pq.write_table(pa.Table.from_pandas(groups, preserve_index=False), os.path.join(out, "groups.parquet"))
    pq.write_table(pa.Table.from_pandas(gsites, preserve_index=False), os.path.join(out, "group_sites.parquet"))
    json.dump({"bank": args.bank, "args": vars(args), "built": pd.Timestamp.now(tz="UTC").isoformat()},
              open(os.path.join(out, "meta.json"), "w"), indent=2)

    tgt = gsites[(gsites["role"] == "target") & gsites["selected"]].drop_duplicates("site_id")
    print("\n== RECOVERY SUMMARY ==", flush=True)
    print(f"groups {len(groups)} | usable {int(groups['usable'].sum())} | selected {len(selected)}", flush=True)
    print(f"roles: {gsites['role'].value_counts().to_dict()} | read errors {int(gsites['error'].notna().sum())}", flush=True)
    for s in ("train", "eval"):
        t = tgt[tgt["split"] == s]
        kinds = sites.set_index("site_id").loc[t["site_id"], "kind"].value_counts().to_dict() if len(t) else {}
        print(f"[{s}] recovered target sites {len(t)} kinds={kinds} "
              f"selected groups {int((groups['selected'] & (groups['split'] == s)).sum())}", flush=True)
    print("RECOVER_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
