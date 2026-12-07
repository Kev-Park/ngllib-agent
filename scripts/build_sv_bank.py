"""Supervoxel-keyed local-flip bank over the WHOLE edit history (any edit time).

The v630 local bank (build_local_bank.py) can only show errors that are visible
in the m630 snapshot. Keying the flip on SUPERVOXELS (ngllib
DatasetSpec.flip_sv_url, em.compose_svs) drops that: an edit made at any time
t is shown by drawing the supervoxels it moved with their pre-edit grouping,
over the v783 world. One site per op; no snapshot timing to resolve -- the
op's own before/after roots ARE the state just before/after it.

  merge  (before roots o1, o2 -> x). The smaller side (level-2 count) is the
         moved piece m. atom = m's supervoxels whose v783 root is X (the v783
         root of the added edges). Rule per atom sv: (X -> m): m is drawn
         detached again. Meshes: X - atom nodes; m = atom nodes.
  split  (before root o -> after n1, n2). The smaller side w is the moved
         piece. atom = w's supervoxels whose v783 root is W (v783 root of the
         removed edges' w-end); B = the other end's v783 root. Rule: (W -> B):
         w is drawn merged into B again. Meshes: B + atom nodes; W - them.

Skipped: ops later REVERSED (edges re-added / re-removed: what is shown would
not be what was fixed), ops without edges/points, ambiguous root lists, a
moved piece over --max-small-svs, atoms with no v783 member, atoms that win no
level-2 node (meshes exist per level-2 node only).

Outputs (<out>/):
  sv_sites.parquet   one row per usable site (kind, t_ms, atom_new, drawn_as,
                     base_obj, atom_l2, neuron, split, points_nm, ...)
  sv_atoms.parquet   site_id -> atom supervoxel ids (list<uint64>)
  sv_skips.parquet   site_id, reason
Tables: scripts/build_sv_bank.py --tables (one rule per supervoxel; a site
overlapping an earlier-accepted site's supervoxels is dropped).

    python scripts/build_sv_bank.py --store /scratch/kp0374/flywire_edit_store --out <dir> [--sample 20000]
    python scripts/build_sv_bank.py --tables --out <dir>
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(__file__))
from build_local_bank import mesh_spec_arrays, retry, roots_map, split_of  # noqa: E402
from build_search_bank import CG_NM, load_details, load_ops  # noqa: E402

T783 = dt.datetime(2023, 9, 30, 5, 10, 1, 441140, tzinfo=dt.timezone.utc)   # materialization metadata


def reversed_ops(det: dict, ts: dict) -> set[int]:
    """Ops whose edges a LATER op toggled back (added -> removed or removed -> added)."""
    hist = defaultdict(list)
    for o, d in det.items():
        for kind in ("added", "removed"):
            for a, b in d[kind]:
                hist[(min(int(a), int(b)), max(int(a), int(b)))].append((ts.get(o, 0), kind, o))
    out = set()
    for evs in hist.values():
        if len(evs) < 2:
            continue
        evs.sort()
        for i, (t, k, o) in enumerate(evs):
            if any(k2 != k and t2 > t for t2, k2, _ in evs[i + 1:]):
                out.add(o)
    return out


def build(args):
    from caveclient import CAVEclient
    cg = CAVEclient(args.datastack).chunkedgraph
    t0 = time.time()
    ops = pd.concat([load_ops(s, 0) for s in args.store]).drop_duplicates("op").reset_index(drop=True)
    det = {}
    for s in args.store:
        det.update(load_details(s, set(ops["op"]) - set(det)))
    ops = ops[ops["op"].isin(list(det))].reset_index(drop=True)
    ts = dict(zip(ops["op"], ops["ts"]))
    rev = reversed_ops(det, ts)
    print(f"[sv] ops {len(ops)} with details; reversed later {len(rev)} ({time.time() - t0:.0f}s)", flush=True)
    cand = ops[~ops["op"].isin(rev)]
    if args.sample:
        cand = cand.sample(n=min(args.sample, len(cand)), random_state=args.seed)
    cand = cand.sort_values("op").reset_index(drop=True)
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        cand = cand.iloc[k::n].reset_index(drop=True)
        args.out = os.path.join(args.out, f"shard_{k:03d}")
    l2_cache: dict[int, int] = {}
    lock = threading.Lock()

    def l2count(roots):
        need = [int(r) for r in roots if int(r) not in l2_cache]
        if need:
            got = retry(lambda: cg.get_leaves_many(np.array(need, np.uint64), stop_layer=2))
            with lock:
                for r, v in got.items():
                    l2_cache[int(r)] = len(v)
        return [l2_cache[int(r)] for r in roots]

    def one(o) -> dict:
        d = det[int(o.op)]
        rec = {"site_id": int(o.op), "status": "skip"}
        try:
            pts = np.asarray(d["pts"], float).reshape(-1, 3) * CG_NM
            edges = d["added"] if o.is_merge else d["removed"]
            if not len(pts) or not edges:
                rec["reason"] = "no edges or points"; return rec
            esv = sorted({int(x) for e in edges for x in e})
            now_e = roots_map(cg, esv, timestamp=T783)
            if o.is_merge:
                sides = [int(r) for r in o.before]
                if len(sides) != 2:
                    rec["reason"] = "merge without two before-roots"; return rec
                X = Counter(now_e[v] for v in esv).most_common(1)[0][0]
                c = l2count(sides)
                m = sides[int(np.argmin(c))]
                svs = [int(v) for v in retry(lambda: cg.get_leaves(m))]
                if len(svs) > args.max_small_svs:
                    rec["reason"] = "moved piece too large"; return rec
                now = roots_map(cg, svs, timestamp=T783)
                atom = [v for v in svs if now.get(v) == X]
                atom_new, drawn, base_obj, neuron = X, m, X, X
            else:
                sides = [int(r) for r in (d["after"] or o.after)]
                if len(sides) != 2:
                    rec["reason"] = "split without two after-roots"; return rec
                c = l2count(sides)
                w = sides[int(np.argmin(c))]
                svs = [int(v) for v in retry(lambda: cg.get_leaves(w))]
                if len(svs) > args.max_small_svs:
                    rec["reason"] = "moved piece too large"; return rec
                wset = set(svs)
                w_end = [v for a, b in edges for v in (int(a), int(b)) if v in wset]
                b_end = [v for a, b in edges for v in (int(a), int(b)) if v not in wset]
                if not w_end or not b_end:
                    rec["reason"] = "edge ends not across the split"; return rec
                W = Counter(now_e[v] for v in w_end).most_common(1)[0][0]
                B = Counter(now_e[v] for v in b_end).most_common(1)[0][0]
                if W == B:
                    rec["reason"] = "sides one object again at v783"; return rec
                now = roots_map(cg, svs, timestamp=T783)
                atom = [v for v in svs if now.get(v) == W]
                atom_new, drawn, base_obj, neuron = W, B, W, B
            if not atom:
                rec["reason"] = "empty atom"; return rec
            l2 = roots_map(cg, atom, stop_layer=2, timestamp=T783)
            aset, won = set(atom), []
            for node in set(l2.values()):
                members = retry(lambda: cg.get_leaves(int(node), stop_layer=1))
                if sum(int(v) in aset for v in members) * 2 > len(members):
                    won.append(int(node))
            if not won:
                rec["reason"] = "atom wins no level-2 node"; rec["atom_svs"] = len(atom); return rec
            ctr = pts.mean(0)
            rec.update(status="ok", kind="merge" if o.is_merge else "split", t_ms=int(o.ts), user=str(o.user),
                       atom_new=int(atom_new), drawn_as=int(drawn), base_obj=int(base_obj),
                       atom_svs=len(atom), atom_l2=json.dumps(sorted(won)), neuron=int(neuron),
                       split=split_of(neuron, args.eval_frac),
                       points_nm=json.dumps(np.round(pts).astype(int).tolist()),
                       cx=float(ctr[0]), cy=float(ctr[1]), cz=float(ctr[2]), atom=atom)
        except Exception as e:  # noqa: BLE001 — one site failing must not stop the bank
            rec["reason"] = f"error: {str(e)[:80]}"
        return rec

    # Checkpoints (preemptible partition): every CKPT results go to
    # <out>/part_*.pkl; a restart loads them and skips those ops.
    import glob
    import pickle
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for f in sorted(glob.glob(os.path.join(args.out, "part_*.pkl"))):
        with open(f, "rb") as fh:
            rows += pickle.load(fh)
    done = {r["site_id"] for r in rows}
    todo = cand[~cand["op"].isin(done)]
    print(f"[sv] resumed {len(rows)} done from checkpoints; {len(todo)} to go", flush=True)
    t1, buf, n_part = time.time(), [], len(glob.glob(os.path.join(args.out, "part_*.pkl")))

    def flush(buf, n):
        tmp = os.path.join(args.out, f"part_{n:05d}.pkl.tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(buf, fh)
        os.replace(tmp, tmp[:-4])

    with ThreadPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(one, list(todo.itertuples()))):
            rows.append(r); buf.append(r)
            if len(buf) >= 2000:
                flush(buf, n_part); n_part += 1; buf = []
                ok = sum(x["status"] == "ok" for x in rows)
                print(f"[sv] {len(rows)}/{len(cand)} ok {ok} ({time.time() - t1:.0f}s)", flush=True)
    if buf:
        flush(buf, n_part)
    # Build tables from the ok rows ALONE (mixed rows make id columns float64,
    # which rounds 18-digit ids -- 2026-12-06).
    okr = [r for r in rows if r["status"] == "ok"]
    atoms = pa.table({"site_id": pa.array([r["site_id"] for r in okr], pa.int64()),
                      "svs": pa.array([r.pop("atom") for r in okr], pa.list_(pa.uint64()))})
    ok = pd.DataFrame(okr)
    for col in ("site_id", "atom_new", "drawn_as", "base_obj", "neuron"):
        ok[col] = ok[col].astype("int64")
    pq.write_table(atoms, os.path.join(args.out, "sv_atoms.parquet"))
    pq.write_table(pa.Table.from_pandas(ok, preserve_index=False), os.path.join(args.out, "sv_sites.parquet"))
    sk = pd.DataFrame([{"site_id": str(r["site_id"]), "reason": r.get("reason", "")} for r in rows
                       if r["status"] != "ok"])
    pq.write_table(pa.Table.from_pandas(sk, preserve_index=False), os.path.join(args.out, "sv_skips.parquet"))
    yr = pd.to_datetime(ok["t_ms"], unit="ms").dt.year if len(ok) else pd.Series(dtype=int)
    print(f"[sv] candidates {len(cand)} -> ok {len(ok)} ({len(ok) / max(1, len(cand)):.0%}); "
          f"kinds {ok['kind'].value_counts().to_dict() if len(ok) else {}}; by year {yr.value_counts().sort_index().to_dict()}",
          flush=True)
    print("[sv] skip reasons:", sk["reason"].str.slice(0, 40).value_counts().head(10).to_dict() if len(sk) else {},
          flush=True)
    if len(ok):
        print(f"[sv] atom svs p10/50/90 {ok['atom_svs'].quantile([.1, .5, .9]).round().tolist()}  "
              f"total {int(ok['atom_svs'].sum())}", flush=True)
    json.dump({"args": vars(args), "t783": T783.isoformat(), "built": pd.Timestamp.now(tz="UTC").isoformat()},
              open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(f"SV_BANK_DONE ({time.time() - t0:.0f}s)", flush=True)


def merge(args):
    """Concatenate shard_*/ builds into <out>/ (sites, atoms, skips)."""
    import glob
    shards = sorted(glob.glob(os.path.join(args.out, "shard_*")))
    for name in ("sv_sites", "sv_atoms", "sv_skips"):
        parts = [pq.read_table(os.path.join(d, f"{name}.parquet")) for d in shards
                 if os.path.exists(os.path.join(d, f"{name}.parquet"))]
        pq.write_table(pa.concat_tables(parts, promote_options="default"), os.path.join(args.out, f"{name}.parquet"))
    n = pq.read_metadata(os.path.join(args.out, "sv_sites.parquet")).num_rows
    print(f"[sv] merged {len(shards)} shards: {n} sites", flush=True)


def overlap_free(g, atoms):
    """Sites of g (time order) whose atoms share no supervoxel with an EARLIER
    site, and their rules. Vectorised (10^8-10^9 supervoxels): a site that
    overlaps an earlier site is dropped even if that one was dropped too --
    conservative, one rule per supervoxel either way."""
    sid = g["site_id"].to_numpy()
    parts = [np.asarray(atoms[s], np.uint64) for s in sid]
    sizes = np.array([len(p) for p in parts], np.int64)
    if not len(parts):
        z = np.zeros(0, np.uint64)
        return [], z, z, z
    sv = np.concatenate(parts)
    rank = np.repeat(np.arange(len(sid)), sizes)
    order = np.lexsort((rank, sv))
    sv_s, rank_s = sv[order], rank[order]
    later = np.zeros(len(sv_s), bool)
    later[1:] = sv_s[1:] == sv_s[:-1]          # same sv, later-ranked site
    bad = np.zeros(len(sid), bool)
    bad[np.unique(rank_s[later])] = True
    keep_rank = np.flatnonzero(~bad)
    m = ~bad[rank]
    newv = np.repeat(g["atom_new"].to_numpy().astype(np.uint64), sizes)[m]
    outv = np.repeat(g["drawn_as"].to_numpy().astype(np.uint64), sizes)[m]
    return sid[keep_rank].tolist(), sv[m], newv, outv


def verdict(v: pd.DataFrame, near_nm=None, min_own_px=None) -> pd.Series:
    """Accepted sites of a verdict parquet: its `passes`, or -- with the
    visibility columns (measure_flip_visibility.py --gate-cols) -- the local
    bank's finalize rule: gate-clean & (targeted or own pixels <= near_nm from
    an edit point) & own_px_max >= min_own_px."""
    if near_nm is None and min_own_px is None:
        return v["passes"].astype(bool)
    ok = (v["explained"].fillna(1.0) >= 1.0) & v["error"].isna()
    hit = v["targeted"].astype(bool)
    if near_nm is not None:
        hit = hit | (v["own_dist_nm"] <= near_nm)
    ok = ok & hit
    if min_own_px is not None:
        ok = ok & (v["own_px_max"].fillna(0) >= min_own_px)
    return ok


def tables(args):
    """<phase>.npz (mesh specs) + <phase>_sv/{ids,new,out}.npy (rules) per phase.
    One rule per supervoxel: sites in time order; a site whose atom shares a
    supervoxel with an already-accepted site is dropped (in_<phase> = False)."""
    sites = pd.read_parquet(os.path.join(args.out, "sv_sites.parquet"))
    atoms = pq.read_table(os.path.join(args.out, "sv_atoms.parquet")).to_pandas().set_index("site_id")["svs"]
    if args.accept:
        acc = set()
        import glob
        files = sorted({f for a in args.accept for f in (glob.glob(a) or [a])})
        print(f"[sv] verdicts from {len(files)} files", flush=True)
        for f in files:
            v = pd.read_parquet(f)
            acc |= set(v.loc[verdict(v, args.near_nm, args.min_own_px), "site_id"])
    for phase in ("train", "eval"):
        g = sites[sites["split"] == phase].sort_values("t_ms")
        if args.accept:
            g = g[g["site_id"].isin(acc)]
        keep, ids, new, out = overlap_free(g, atoms)
        # in_<phase> = exactly the drawn sites of the LATEST table (targets must
        # equal what is drawn); the pre-acceptance set is kept as cand_<phase>.
        if args.accept and f"in_{phase}" in sites and f"cand_{phase}" not in sites:
            sites[f"cand_{phase}"] = sites[f"in_{phase}"]
        sites[f"in_{phase}"] = sites["site_id"].isin(keep)
        tag = f"{phase}{args.suffix}"
        path = os.path.join(args.out, f"{tag}.npz")
        np.savez(path, **mesh_spec_arrays(g[g["site_id"].isin(keep)]))
        d = os.path.splitext(path)[0] + "_sv"
        os.makedirs(d, exist_ok=True)
        order = np.argsort(ids, kind="stable")
        for k, v in (("ids", ids), ("new", new), ("out", out)):
            np.save(os.path.join(d, f"{k}.npy"), np.asarray(v, np.uint64)[order])
        # distinct (fixed, drawn) pairs: one per site, vs ~10^8 rules (ngllib flip_sv_patterns)
        kept = g[g["site_id"].isin(keep)]
        pat = np.unique(np.stack([kept["atom_new"].to_numpy(np.uint64), kept["drawn_as"].to_numpy(np.uint64)], 1),
                        axis=0)
        np.save(os.path.join(d, "pat.npy"), pat.reshape(-1, 2))
        print(f"[sv] {tag}: {len(keep)}/{len(g)} sites (overlap dropped {len(g) - len(keep)}); "
              f"{len(ids)} supervoxel rules ({ids.nbytes * 3 / 2**20:.0f} MB mmap)", flush=True)
    sites.to_parquet(os.path.join(args.out, "sv_sites.parquet"), index=False)
    print("SV_TABLES_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tables", action="store_true", help="write flip tables from an existing build")
    ap.add_argument("--accept", action="append", default=[], help="verdict parquets or globs (site_id, passes / gate-cols columns) for --tables")
    ap.add_argument("--suffix", default="", help="table name suffix, e.g. _gated")
    ap.add_argument("--near-nm", type=float, help="--accept: also untargeted sites with own pixels this close")
    ap.add_argument("--min-own-px", type=int, help="--accept: visibility floor (own_px_max), e.g. 196")
    ap.add_argument("--sample", type=int, default=0, help="random N candidate ops (pilot)")
    ap.add_argument("--shard", help="k/n: every n-th candidate op from k, into <out>/shard_<k>/")
    ap.add_argument("--merge", action="store_true", help="concatenate <out>/shard_*/ into <out>/")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-frac", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-small-svs", type=int, default=200_000)
    ap.add_argument("--datastack", default="flywire_fafb_public")
    args = ap.parse_args()
    if args.merge:
        merge(args)
    elif args.tables:
        tables(args)
    else:
        if not args.store:
            ap.error("--store is required to build")
        build(args)


if __name__ == "__main__":
    main()
