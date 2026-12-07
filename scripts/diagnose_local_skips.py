"""Why did build_local_bank.py skip sites? (sample, CAVE, CPU)

no clear atom pattern -- every edge of the site's ops is classified by the
snapshot roots of its two supervoxels (v630 bracket lo/hi, v783 = now):
  no_edges        op has no edges in the store
  bracket         an end changed root inside the v630 date bracket
  missing         an end has no root
  merge_already   added edge, ends already one object at v630
  merge_undone    added edge, ends separate again at v783
  split_already   removed edge, ends already separate at v630
  split_undone    removed edge, ends one object again at v783
  clean           would vote (should not occur for skipped sites)
the site gets its most common class.

atom wins no level-2 node -- the atom (as the builder derives it) and, per
level-2 node it touches, its share of the node's supervoxels: n_svs, n_l2,
best_share (< 0.5 by definition), and the atom's total sv count vs passing sites.

    python scripts/diagnose_local_skips.py --bank <local_bank dir> --n 500
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

sys.path.insert(0, os.path.dirname(__file__))
from build_local_bank import T_HI, T_LO, retry, roots_map  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True, help="local_bank dir (meta.json names the source bank + stores)")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    meta = json.load(open(os.path.join(args.bank, "meta.json")))
    src, stores = meta["args"]["bank"], meta["args"]["store"]
    from caveclient import CAVEclient
    cg = CAVEclient(meta["args"].get("datastack", "flywire_fafb_public")).chunkedgraph
    t_lo, t_hi = pd.Timestamp(T_LO).to_pydatetime(), pd.Timestamp(T_HI).to_pydatetime()

    skips = pd.read_parquet(os.path.join(args.bank, "local_skips.parquet"))
    skips["site_id"] = skips["site_id"].astype("int64")
    sites = pd.read_parquet(os.path.join(src, "sites.parquet"))
    units = pd.read_parquet(os.path.join(src, "units.parquet"))[["unit_id", "n_ops"]].rename(columns={"n_ops": "unit_ops"})
    sites = sites.merge(units, on="unit_id")
    out = {}
    for reason in ("no clear atom pattern", "atom wins no level-2 node"):
        ids = skips.loc[skips["reason"] == reason, "site_id"]
        samp = sites[sites["site_id"].isin(set(ids))].sample(n=min(args.n, len(ids)), random_state=0)
        op_ids = sorted({int(o) for s in samp["op_ids"] for o in json.loads(s)})
        edges = {}
        for st in stores:
            tab = ds.dataset(os.path.join(st, "ops"), format="parquet").to_table(
                columns=["operation_id", "added_edges", "removed_edges"], filter=ds.field("operation_id").isin(op_ids))
            for o, a, r in zip(tab.column("operation_id").to_pylist(), tab.column("added_edges").to_pylist(),
                               tab.column("removed_edges").to_pylist()):
                edges[int(o)] = {"added": json.loads(a) if a and a != "null" else [],
                                 "removed": json.loads(r) if r and r != "null" else []}
        esv = {int(x) for e in edges.values() for k in ("added", "removed") for p in e[k] for x in p}
        r_lo, r_hi, r_now = roots_map(cg, esv, timestamp=t_lo), roots_map(cg, esv, timestamp=t_hi), roots_map(cg, esv)

        def classify(s):
            c = Counter()
            votes = Counter()
            for o in json.loads(s.op_ids):
                e = edges.get(int(o))
                if not e or not (e["added"] or e["removed"]):
                    c["no_edges"] += 1
                    continue
                for kind in ("added", "removed"):
                    for a, b in e[kind]:
                        a, b = int(a), int(b)
                        if None in (r_lo.get(a), r_lo.get(b), r_hi.get(a), r_hi.get(b), r_now.get(a), r_now.get(b)):
                            c["missing"] += 1
                        elif r_lo[a] != r_hi[a] or r_lo[b] != r_hi[b]:
                            c["bracket"] += 1
                        elif kind == "added":
                            if r_hi[a] == r_hi[b]:
                                c["merge_already"] += 1
                            elif r_now[a] != r_now[b]:
                                c["merge_undone"] += 1
                            else:
                                c["clean"] += 1
                                votes[("merge", tuple(sorted((r_hi[a], r_hi[b]))), r_now[a])] += 1
                        else:
                            if r_hi[a] != r_hi[b]:
                                c["split_already"] += 1
                            elif r_now[a] == r_now[b]:
                                c["split_undone"] += 1
                            else:
                                c["clean"] += 1
                                votes[("split", r_hi[a], tuple(sorted((r_now[a], r_now[b]))))] += 1
            return c, (votes.most_common(1)[0][0] if votes else None)

        rows = []
        if reason == "no clear atom pattern":
            for s in samp.itertuples():
                c, _ = classify(s)
                rows.append({"site_id": s.site_id, "kind": s.kind, "unit_ops": s.unit_ops, "n_ops": s.n_ops,
                             "class": c.most_common(1)[0][0] if c else "no_ops", **{f"n_{k}": v for k, v in c.items()}})
        else:
            def atom_stats(s):
                _, k = classify(s)
                rec = {"site_id": s.site_id, "kind": s.kind, "unit_ops": s.unit_ops}
                if k is None:
                    return {**rec, "note": "no pattern now"}
                try:
                    if k[0] == "merge":
                        o1, o2 = k[1]
                        n1 = len(retry(lambda: cg.get_leaves(int(o1), stop_layer=2)))
                        n2 = len(retry(lambda: cg.get_leaves(int(o2), stop_layer=2)))
                        m = o1 if n1 <= n2 else o2
                        svs = [int(v) for v in retry(lambda: cg.get_leaves(int(m)))]
                        now = roots_map(cg, svs)
                        atom = [v for v in svs if now.get(v) == k[2]]
                    else:
                        n1, n2 = k[2]
                        c1 = len(retry(lambda: cg.get_leaves(int(n1), stop_layer=2)))
                        c2 = len(retry(lambda: cg.get_leaves(int(n2), stop_layer=2)))
                        w = n1 if c1 <= c2 else n2
                        svs = [int(v) for v in retry(lambda: cg.get_leaves(int(w)))]
                        at_hi, at_lo = roots_map(cg, svs, timestamp=t_hi), roots_map(cg, svs, timestamp=t_lo)
                        atom = [v for v in svs if at_hi.get(v) == k[1] and at_lo.get(v) == k[1]]
                    if not atom:
                        return {**rec, "note": "empty atom"}
                    l2 = roots_map(cg, atom, stop_layer=2)
                    shares = []
                    for node in set(l2.values()):
                        members = retry(lambda: cg.get_leaves(int(node), stop_layer=1))
                        shares.append(sum(1 for v in members if int(v) in set(atom)) / max(1, len(members)))
                    return {**rec, "n_svs": len(atom), "n_l2": len(shares), "best_share": max(shares),
                            "piece_svs": len(svs)}
                except Exception as e:  # noqa: BLE001
                    return {**rec, "note": f"error {str(e)[:60]}"}
            with ThreadPoolExecutor(args.workers) as ex:
                rows = list(ex.map(atom_stats, list(samp.itertuples())))
        df = pd.DataFrame(rows)
        df.to_parquet(os.path.join(args.bank, f"diag_{reason.split()[0]}.parquet"), index=False)
        print(f"== {reason}: {len(ids)} skipped, sample {len(df)}", flush=True)
        if "class" in df:
            print(df["class"].value_counts().to_string(), flush=True)
            print("by kind:", df.groupby("kind")["class"].value_counts().unstack(fill_value=0).to_string(), flush=True)
            print(f"unit_ops median {df['unit_ops'].median():.0f} vs all candidates "
                  f"{sites['unit_ops'].median():.0f}", flush=True)
        else:
            if "note" in df:
                print("notes:", df["note"].value_counts(dropna=True).to_dict(), flush=True)
            d = df.dropna(subset=["n_svs"]) if "n_svs" in df else df.iloc[0:0]
            if len(d):
                print(f"atom svs p10/50/90 {d['n_svs'].quantile([.1, .5, .9]).round().tolist()}  "
                      f"l2 nodes touched p50 {d['n_l2'].median():.0f}  best share p50 {d['best_share'].median():.2f} "
                      f"p90 {d['best_share'].quantile(.9):.2f}  share>=0.25 {np.mean(d['best_share'] >= .25):.0%}",
                      flush=True)
                ok = pd.read_parquet(os.path.join(args.bank, "local_sites.parquet"))
                print(f"passing local sites atom svs p10/50/90 {ok['atom_svs'].quantile([.1, .5, .9]).round().tolist()}",
                      flush=True)
    print("DIAG_DONE", flush=True)


if __name__ == "__main__":
    main()
