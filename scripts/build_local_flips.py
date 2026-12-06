"""Pilot of LOCAL flips: one recorded edit shown in its error state, nothing else.

An ATOM is a piece of tissue with one v630 and one v783 segment. One edit only
rearranges a few atoms; drawing just those in their pre-edit grouping (ngllib
em.compose_pairs) shows that error while the neuron keeps one identity and its
other errors stay fixed -- so errors in dense, heavily edited neurons become
usable one at a time.

Per candidate site (present, not ambiguous, kept; stability is recorded but
not required -- the context is the final state anyway):
  merge  edge supervoxels were in two v630 segments and are now in one (X):
         the SMALLER atom is detached under its v630 label.
  split  edge supervoxels were in one v630 segment and are now in two:
         the SMALLER atom is reattached under the larger side's v783 label.
Sites are chosen atom-disjointly. Meshes: every touched v783 segment's
current level-2 nodes are assigned to the atom most of their supervoxels
belong to; drawn segments whose node set changed are listed as level-2 parts.

Writes <out>/pilot.npz (pair_old/pair_new/pair_out + cut_roots/cut_offsets/
cut_l2) and <out>/pilot_sites.parquet.

    python scripts/build_local_flips.py --bank <bank> --store <store> --out <dir> --n 100
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

T_LO = "2023-03-16T07:46:47Z"
T_HI = "2023-03-31T00:11:28Z"


def get_roots(cg, svs, ts=None, stop_layer=None, chunk=50_000) -> dict[int, int]:
    svs = np.asarray(sorted(set(int(x) for x in svs)), dtype=np.uint64)
    out = {}
    for i in range(0, len(svs), chunk):
        part = svs[i:i + chunk]
        kw = {}
        if ts is not None:
            kw["timestamp"] = ts
        if stop_layer is not None:
            kw["stop_layer"] = stop_layer
        for k in range(5):
            try:
                r = cg.get_roots(part, **kw)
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
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--dense-frac", type=float, default=0.8,
                    help="share of the pilot drawn from units with >= --dense-ops edits")
    ap.add_argument("--dense-ops", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-obj-svs", type=int, default=400_000,
                    help="skip touched segments with more supervoxels (pilot cost bound)")
    ap.add_argument("--datastack", default="flywire_fafb_public")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    from caveclient import CAVEclient
    cg = CAVEclient(args.datastack).chunkedgraph
    t_lo, t_hi = pd.Timestamp(T_LO).to_pydatetime(), pd.Timestamp(T_HI).to_pydatetime()

    sites = pd.read_parquet(os.path.join(args.bank, "sites.parquet"))
    units = pd.read_parquet(os.path.join(args.bank, "units.parquet"))[["unit_id", "n_ops"]].rename(
        columns={"n_ops": "unit_ops"})
    cand = sites[sites["present"].astype(bool) & ~sites["ambiguous"].astype(bool)
                 & sites["kept"].astype(bool)].merge(units, on="unit_id")
    rng = np.random.default_rng(args.seed)
    dense = cand[cand["unit_ops"] >= args.dense_ops]
    sparse = cand[cand["unit_ops"] < args.dense_ops]
    n_d = int(round(args.n * args.dense_frac * 3))       # oversample: some fail below
    pool = pd.concat([dense.sample(min(n_d, len(dense)), random_state=args.seed),
                      sparse.sample(min(args.n * 3 - n_d, len(sparse)), random_state=args.seed)])
    print(f"[local] candidates {len(cand)} (dense {len(dense)}); pool {len(pool)}", flush=True)

    # edge supervoxels of the pool's ops
    op_ids = sorted({int(o) for s in pool["op_ids"] for o in json.loads(s)})
    edges = {}
    for st in args.store:
        tab = ds.dataset(os.path.join(st, "ops"), format="parquet").to_table(
            columns=["operation_id", "added_edges", "removed_edges"], filter=ds.field("operation_id").isin(op_ids))
        for o, a, r in zip(tab.column("operation_id").to_pylist(), tab.column("added_edges").to_pylist(),
                           tab.column("removed_edges").to_pylist()):
            edges[int(o)] = {"added": json.loads(a) if a and a != "null" else [],
                             "removed": json.loads(r) if r and r != "null" else []}
    esv = {int(x) for e in edges.values() for k in ("added", "removed") for p in e[k] for x in p}
    r_lo, r_hi, r_now = get_roots(cg, esv, t_lo), get_roots(cg, esv, t_hi), get_roots(cg, esv)

    # ---- atoms per site (from its edges); sizes/meshes need the touched objects
    proto = []
    for s in pool.itertuples():
        votes = Counter()
        for o in json.loads(s.op_ids):
            e = edges.get(int(o))
            if not e:
                continue
            for kind in ("added", "removed"):
                for a, b in e[kind]:
                    a, b = int(a), int(b)
                    if r_lo.get(a) != r_hi.get(a) or r_lo.get(b) != r_hi.get(b):
                        continue                       # v630 identity uncertain
                    oa, ob, na, nb = r_hi[a], r_hi[b], r_now.get(a), r_now.get(b)
                    if kind == "added" and oa != ob and na == nb and na:
                        votes[("merge", tuple(sorted((oa, ob))), na)] += 1
                    elif kind == "removed" and oa == ob and na != nb and na and nb:
                        votes[("split", oa, tuple(sorted((na, nb))))] += 1
        if votes:
            proto.append((s, votes.most_common(1)[0][0]))
    touched = {x for _, k in proto for x in ([k[2]] if k[0] == "merge" else list(k[2]))}
    print(f"[local] sites with a clear atom pattern {len(proto)}; touched v783 segments {len(touched)}", flush=True)

    # ---- per touched v783 segment: supervoxels -> v630 segment and current L2
    sv_old, sv_l2, obj_svs = {}, {}, {}
    for i, x in enumerate(sorted(touched)):
        try:
            svs = [int(v) for v in cg.get_leaves(int(x))]
        except Exception as e:  # noqa: BLE001
            print(f"[local] leaves {x} failed: {str(e)[:80]}", flush=True)
            continue
        if len(svs) > args.max_obj_svs:
            print(f"[local] skip {x}: {len(svs)} supervoxels", flush=True)
            continue
        obj_svs[x] = svs
        sv_old.update(get_roots(cg, svs, t_hi))
        sv_l2.update(get_roots(cg, svs, None, stop_layer=2))
        if (i + 1) % 25 == 0:
            print(f"[local] objects {i + 1}/{len(touched)}", flush=True)
    atom_size = Counter((sv_old[v], x) for x, svs in obj_svs.items() for v in svs)
    # Level-2 nodes each atom WINS (majority of the node's supervoxels). Meshes
    # exist only per level-2 node, so an atom that wins none cannot be drawn
    # differently in 3D: its 2D change would have no 3D counterpart, and a
    # detached piece would fall back to its whole v630 object's mesh. Such
    # sites are skipped (pilot 2026-12-06: 19/100, atoms of median 2 svs).
    atom_l2 = Counter()
    for x, svs in obj_svs.items():
        per_l2 = defaultdict(Counter)
        for v in svs:
            per_l2[sv_l2[v]][sv_old[v]] += 1
        for c in per_l2.values():
            atom_l2[(c.most_common(1)[0][0], x)] += 1

    # ---- rules, atom-disjoint selection
    used, rules, rows = set(), {}, []
    n_sub_l2 = 0
    for s, k in proto:
        if len(rows) >= args.n:
            break
        if k[0] == "merge":
            (o1, o2), x = k[1], k[2]
            if x not in obj_svs:
                continue
            a1, a2 = (o1, x), (o2, x)
            if not atom_size[a1] or not atom_size[a2]:
                continue
            small = a1 if atom_size[a1] <= atom_size[a2] else a2
            atoms, rule = {a1, a2}, {small: small[0]}          # detach under its v630 label
        else:
            o, (n1, n2) = k[1], k[2]
            if n1 not in obj_svs or n2 not in obj_svs:
                continue
            a1, a2 = (o, n1), (o, n2)
            if not atom_size[a1] or not atom_size[a2]:
                continue
            small, big = (a1, a2) if atom_size[a1] <= atom_size[a2] else (a2, a1)
            atoms, rule = {a1, a2}, {small: big[1]}            # reattach to the larger side
        if atoms & used:
            continue
        (sm_atom,) = rule.keys()
        if atom_l2[sm_atom] == 0:
            n_sub_l2 += 1
            continue
        used |= atoms
        rules.update(rule)
        (sm, out_label), = rule.items()
        rows.append({"site_id": int(s.site_id), "kind": k[0], "unit_ops": int(s.unit_ops),
                     "stable": bool(s.stable), "atom_old": int(sm[0]), "atom_new": int(sm[1]),
                     "drawn_as": int(out_label), "atom_svs": int(atom_size[sm]),
                     "other_svs": int(atom_size[next(iter(atoms - {sm}))]),
                     "points_nm": s.points_nm, "split": s.split})
    print(f"[local] skipped {n_sub_l2} sites whose moved atom wins no level-2 node", flush=True)
    print(f"[local] selected {len(rows)} sites ({Counter(r['kind'] for r in rows)}), "
          f"dense {sum(r['unit_ops'] >= args.dense_ops for r in rows)}", flush=True)

    # ---- meshes: drawn segment -> level-2 nodes, for every touched segment
    sel_objs = {r["atom_new"] for r in rows} | {r["drawn_as"] for r in rows if r["kind"] == "split"}
    parts = defaultdict(set)
    changed = set()
    for x in sel_objs:
        if x not in obj_svs:
            continue
        per_l2 = defaultdict(Counter)
        for v in obj_svs[x]:
            per_l2[sv_l2[v]][sv_old[v]] += 1
        for l2, c in per_l2.items():
            old = c.most_common(1)[0][0]
            drawn = rules.get((old, x), x)
            parts[drawn].add(int(l2))
            if drawn != x:
                changed |= {drawn, x}
    roots_out, offsets, l2_out = [], [0], []
    for d in sorted(changed):
        if parts.get(d):
            roots_out.append(d); l2_out += sorted(parts[d]); offsets.append(len(l2_out))
    pairs = sorted(rules.items())
    np.savez(os.path.join(args.out, "pilot.npz"),
             pair_old=np.array([a[0] for a, _ in pairs], np.uint64),
             pair_new=np.array([a[1] for a, _ in pairs], np.uint64),
             pair_out=np.array([o for _, o in pairs], np.uint64),
             cut_roots=np.array(roots_out, np.uint64), cut_offsets=np.array(offsets, np.int64),
             cut_l2=np.array(l2_out, np.uint64))
    pq.write_table(pa.Table.from_pylist(rows), os.path.join(args.out, "pilot_sites.parquet"))
    print(f"[local] pilot.npz: {len(pairs)} atom rules, {len(roots_out)} segments drawn from level-2 parts "
          f"({len(l2_out)} nodes)", flush=True)
    print("LOCAL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
