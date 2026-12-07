"""Full-scale LOCAL-flip bank: every usable recorded error as its own flip.

A local flip redraws only one edit's moved ATOM (a piece with one v630 and one
v783 segment) in its pre-edit grouping -- see build_local_flips.py (pilot) and
ngllib em.compose_pairs. This builder scales it by touching only the SMALL
side of each edit at supervoxel level:

  merge  two v630 segments now one (x). The smaller (by level-2 count) is the
         moved piece m: atom = m's supervoxels now in x; drawn detached as m.
         x's mesh = its static mesh MINUS the atom's level-2 nodes.
  split  one v630 segment o now two. The smaller current side w holds the
         atom = w's supervoxels whose v630 segment is o; drawn as the larger
         side b. b's mesh = static + the atom's nodes; w's = static - them.

The atom must WIN at least one level-2 node (most of the node's supervoxels):
meshes exist per node only. Candidates: present at v630, not ambiguous, kept.
Train/eval split is per NEURON (the object the error is drawn on), 80/20 by a
hash of its id -- so errors inside giant tangles reach eval too; the other
phase's neurons are drawn fixed.

Output (<out>/):
  local_sites.parquet   one row per usable site (atom, drawn label, split, ...)
  <phase>.npz           pair_old/pair_new/pair_out (compose_pairs rules) and the
                        mesh spec per changed drawn label: mesh_label,
                        mesh_base (static root or 0), add_* / sub_* CSR of
                        level-2 nodes -- consumed by ngllib's mesh assembly.

    python scripts/build_local_bank.py --bank <bank> --store <store> --out <dir>
"""

from __future__ import annotations

import argparse
import hashlib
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
import pyarrow.dataset as ds
import pyarrow.parquet as pq

T_LO = "2023-03-16T07:46:47Z"
T_HI = "2023-03-31T00:11:28Z"


def retry(fn, tries=5):
    for k in range(tries):
        try:
            return fn()
        except Exception:  # noqa: BLE001 — transient server errors; back off
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


def roots_map(cg, svs, **kw) -> dict[int, int]:
    svs = np.asarray(sorted({int(x) for x in svs}), dtype=np.uint64)
    out = {}
    for i in range(0, len(svs), 50_000):
        part = svs[i:i + 50_000]
        r = retry(lambda: cg.get_roots(part, **kw))
        out.update(zip(part.tolist(), np.asarray(r).tolist()))
    return out


def split_of(neuron: int, eval_frac: float) -> str:
    h = int(hashlib.sha256(str(int(neuron)).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "eval" if h < eval_frac else "train"


def mesh_spec_arrays(g) -> dict:
    """Mesh specs per drawn label whose geometry a set of local flips changes:
    static base (0 = none) +/- the atoms' level-2 nodes (merge: x = base_obj
    loses the atom, the detached piece m = drawn_as is the atom alone; split:
    b = drawn_as gains it, w = base_obj loses it). CSR arrays for the npz."""
    add, sub, base = defaultdict(set), defaultdict(set), {}
    for r in g.itertuples():
        nodes = set(json.loads(r.atom_l2))
        if r.kind == "merge":
            base.setdefault(r.base_obj, r.base_obj); sub[r.base_obj] |= nodes
            base.setdefault(r.drawn_as, 0); add[r.drawn_as] |= nodes
        else:
            base.setdefault(r.drawn_as, r.drawn_as); add[r.drawn_as] |= nodes
            base.setdefault(r.base_obj, r.base_obj); sub[r.base_obj] |= nodes
    labels = sorted(base)

    def csr(d):
        off, flat = [0], []
        for lab in labels:
            flat += sorted(d.get(lab, ())); off.append(len(flat))
        return np.array(off, np.int64), np.array(flat, np.uint64)
    a_off, a_l2 = csr(add); s_off, s_l2 = csr(sub)
    return dict(mesh_label=np.array(labels, np.uint64), mesh_base=np.array([base[l] for l in labels], np.uint64),
                add_offsets=a_off, add_l2=a_l2, sub_offsets=s_off, sub_l2=s_l2)


def write_phase_table(g, path):
    """Write a phase's flip table from its site rows (one rule per atom; first
    site wins). Returns the kept site ids. Rules: compose_pairs (old, new) ->
    drawn label. Mesh specs per changed drawn label: static base +/- the atoms'
    level-2 nodes (merge: x loses the atom, m is the atom alone; split: b gains
    it, w loses it)."""
    rules, seen, keep = {}, set(), []
    for r in g.itertuples():
        key = (r.atom_old, r.atom_new)
        if key in seen:
            continue
        seen.add(key); rules[key] = r.drawn_as; keep.append(r.site_id)
    pairs = sorted(rules.items())
    np.savez(path, pair_old=np.array([k[0] for k, _ in pairs], np.uint64),
             pair_new=np.array([k[1] for k, _ in pairs], np.uint64),
             pair_out=np.array([v for _, v in pairs], np.uint64),
             **mesh_spec_arrays(g[g["site_id"].isin(keep)]))
    return keep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--store", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-frac", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0, help="first N candidates (smoke)")
    ap.add_argument("--max-small-svs", type=int, default=200_000)
    ap.add_argument("--datastack", default="flywire_fafb_public")
    ap.add_argument("--t630", default=None,
                    help="exact v630 time (materialization metadata: 2023-03-21T08:10:01.194185Z); "
                         "default = the old sampled bracket T_LO..T_HI")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    from caveclient import CAVEclient
    cg = CAVEclient(args.datastack).chunkedgraph
    t_lo, t_hi = (pd.Timestamp(args.t630 or T_LO).to_pydatetime(), pd.Timestamp(args.t630 or T_HI).to_pydatetime())

    sites = pd.read_parquet(os.path.join(args.bank, "sites.parquet"))
    units = pd.read_parquet(os.path.join(args.bank, "units.parquet"))[["unit_id", "n_ops"]].rename(
        columns={"n_ops": "unit_ops"})
    cand = sites[sites["present"].astype(bool) & ~sites["ambiguous"].astype(bool)
                 & sites["kept"].astype(bool)].merge(units, on="unit_id")
    if args.limit:
        cand = cand.sample(min(args.limit, len(cand)), random_state=1)
    print(f"[lbank] candidates {len(cand)}", flush=True)

    op_ids = sorted({int(o) for s in cand["op_ids"] for o in json.loads(s)})
    edges = {}
    for st in args.store:
        tab = ds.dataset(os.path.join(st, "ops"), format="parquet").to_table(
            columns=["operation_id", "added_edges", "removed_edges"], filter=ds.field("operation_id").isin(op_ids))
        for o, a, r in zip(tab.column("operation_id").to_pylist(), tab.column("added_edges").to_pylist(),
                           tab.column("removed_edges").to_pylist()):
            edges[int(o)] = {"added": json.loads(a) if a and a != "null" else [],
                             "removed": json.loads(r) if r and r != "null" else []}
    esv = {int(x) for e in edges.values() for k in ("added", "removed") for p in e[k] for x in p}
    print(f"[lbank] edge supervoxels {len(esv)}", flush=True)
    r_lo, r_hi, r_now = roots_map(cg, esv, timestamp=t_lo), roots_map(cg, esv, timestamp=t_hi), roots_map(cg, esv)

    l2count_cache: dict[int, int] = {}
    lock = threading.Lock()

    def l2count(root: int) -> int:
        with lock:
            if root in l2count_cache:
                return l2count_cache[root]
        n = len(retry(lambda: cg.get_leaves(int(root), stop_layer=2)))
        with lock:
            l2count_cache[root] = n
        return n

    def pattern(s):
        votes = Counter()
        for o in json.loads(s.op_ids):
            e = edges.get(int(o))
            if not e:
                continue
            for kind in ("added", "removed"):
                for a, b in e[kind]:
                    a, b = int(a), int(b)
                    if r_lo.get(a) != r_hi.get(a) or r_lo.get(b) != r_hi.get(b):
                        continue
                    oa, ob, na, nb = r_hi[a], r_hi[b], r_now.get(a), r_now.get(b)
                    if kind == "added" and oa != ob and na == nb and na:
                        votes[("merge", tuple(sorted((oa, ob))), na)] += 1
                    elif kind == "removed" and oa == ob and na != nb and na and nb:
                        votes[("split", oa, tuple(sorted((na, nb))))] += 1
        return votes.most_common(1)[0][0] if votes else None

    def one(s):
        rec = {"site_id": int(s.site_id), "status": "skip"}
        try:
            k = pattern(s)
            if k is None:
                rec["reason"] = "no clear atom pattern"; return rec
            if k[0] == "merge":
                (o1, o2), x = k[1], k[2]
                m, big_old = (o1, o2) if l2count(o1) <= l2count(o2) else (o2, o1)
                small_svs = [int(v) for v in retry(lambda: cg.get_leaves(int(m)))]
                if len(small_svs) > args.max_small_svs:
                    rec["reason"] = "moved piece too large"; return rec
                now = roots_map(cg, small_svs)
                atom = [v for v in small_svs if now.get(v) == x]
                atom_old, atom_new, drawn, base_obj = m, x, m, x
            else:
                o, (n1, n2) = k[1], k[2]
                w, b = (n1, n2) if l2count(n1) <= l2count(n2) else (n2, n1)
                small_svs = [int(v) for v in retry(lambda: cg.get_leaves(int(w)))]
                if len(small_svs) > args.max_small_svs:
                    rec["reason"] = "moved piece too large"; return rec
                at_hi = roots_map(cg, small_svs, timestamp=t_hi)
                at_lo = roots_map(cg, small_svs, timestamp=t_lo)
                atom = [v for v in small_svs if at_hi.get(v) == o and at_lo.get(v) == o]
                atom_old, atom_new, drawn, base_obj = o, w, b, w
            if not atom:
                rec["reason"] = "empty atom"; return rec
            # level-2 nodes the atom WINS (majority of the node's supervoxels)
            l2 = roots_map(cg, atom, stop_layer=2)
            aset, won = set(atom), []
            for node in set(l2.values()):
                members = retry(lambda: cg.get_leaves(int(node), stop_layer=1))
                if sum(int(v) in aset for v in members) * 2 > len(members):
                    won.append(int(node))
            if not won:
                rec["reason"] = "atom wins no level-2 node"; return rec
            neuron = x if k[0] == "merge" else b
            rec.update(status="ok", kind=k[0], atom_old=int(atom_old), atom_new=int(atom_new), drawn_as=int(drawn),
                       base_obj=int(base_obj), atom_svs=len(atom), atom_l2=json.dumps(sorted(won)),
                       neuron=int(neuron), split=split_of(neuron, args.eval_frac), unit_ops=int(s.unit_ops),
                       stable=bool(s.stable), points_nm=s.points_nm, cx=float(s.cx), cy=float(s.cy), cz=float(s.cz))
        except Exception as e:  # noqa: BLE001 — one site failing must not stop the bank
            rec["reason"] = f"error: {str(e)[:80]}"
        return rec

    rows, t0 = [], time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(one, list(cand.itertuples()))):
            rows.append(r)
            if (i + 1) % 2000 == 0:
                ok = sum(x["status"] == "ok" for x in rows)
                print(f"[lbank] {i + 1}/{len(cand)} ok {ok} ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    print("[lbank] outcome:", df["status"].value_counts().to_dict(), flush=True)
    print("[lbank] skip reasons:", df.loc[df["status"] == "skip", "reason"].str.slice(0, 30).value_counts().head(8).to_dict(),
          flush=True)
    # Build the usable table from the ok rows ALONE: mixing in skip rows (no
    # ids) makes pandas store the id columns as float64, which silently rounds
    # 18-digit segment ids (2026-12-06 smoke: corrupted mesh labels).
    ok = pd.DataFrame([r for r in rows if r["status"] == "ok"])
    for col in ("site_id", "atom_old", "atom_new", "drawn_as", "base_obj", "neuron"):
        ok[col] = ok[col].astype("int64")
    ok["in_train"] = False
    ok["in_eval"] = False

    for phase in ("train", "eval"):
        g = ok[ok["split"] == phase]
        keep = write_phase_table(g, os.path.join(args.out, f"{phase}.npz"))
        ok.loc[ok["site_id"].isin(keep), f"in_{phase}"] = True
        print(f"[lbank] {phase}: {len(keep)} local flips "
              f"(merge {int((g['kind'] == 'merge').sum())} / split {int((g['kind'] == 'split').sum())}); "
              f"dense (unit edits>=50) {int((g['unit_ops'] >= 50).sum())}", flush=True)
    pq.write_table(pa.Table.from_pandas(ok, preserve_index=False), os.path.join(args.out, "local_sites.parquet"))
    pq.write_table(pa.Table.from_pandas(df.loc[df["status"] != "ok", ["site_id", "reason"]].astype(str),
                                        preserve_index=False), os.path.join(args.out, "local_skips.parquet"))
    json.dump({"bank": args.bank, "args": vars(args), "built": pd.Timestamp.now(tz="UTC").isoformat()},
              open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print("LBANK_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
