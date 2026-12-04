"""Build the v630 search-task bank from the raw edit store (stage 2 of the pipeline).

Design: SEARCH_ENV_CONSIDERATIONS.md + memory of 2026-12-03 (unit flip). Edits
made after the v630 snapshot are grouped into EDIT-CONNECTED UNITS (roots linked
by any post-v630 edit). A unit's v630 objects and v783 objects cover the same
supervoxels, so each unit can be shown erroneous (m630) or fixed (m783)
independently, with no cut geometry. Units are split 80/20 train/eval,
stratified; at train time train units are erroneous and eval units fixed, at
eval time the reverse.

Per site (same-session cluster of edits), the "evident" criteria:
  1 present   the error exists in v630: a split's removed edges join ONE root
              at T, a merge's added edge joins TWO roots at T (get_roots on the
              edge supervoxels). Ops inside the uncertain v630 window whose
              answer differs between the window ends are marked ambiguous.
  2 stable    no other edit within --radius-um between T and the fix (what we
              show is what the proofreader fixed).
  3 kept      the fix was not later reversed (edges re-added / re-removed).
  4 visible   the moved piece is big enough (L2 count) — measured on a SAMPLE
              here (--size-sample); the threshold is chosen from it later.
  5 located   edits grouped into one site; spread reported.
A unit is FLIP-ELIGIBLE only if every present site in it passes 1-3 (else
flipping it would show a visible error we do not reward); ineligible units are
always shown fixed.

    uv run --no-sync python scripts/build_search_bank.py \
        --store /scratch/kp0374/flywire_edit_store --out /scratch/kp0374/search_bank_v630_pilot
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

CG_NM = np.array([16.0, 16.0, 40.0])        # raw ChunkedGraph op coords -> nm
MS = 10**6                                   # pandas ns -> ms


def ids(s) -> list[int]:
    if s is None:
        return []
    return [int(x) for x in str(s).strip("[]").replace(",", " ").split() if x not in ("", "None")]


def ms(iso: str) -> int:
    return pd.Timestamp(iso).tz_convert("UTC").value // MS if pd.Timestamp(iso).tzinfo \
        else pd.Timestamp(iso, tz="UTC").value // MS


def to_ms(v) -> int | None:
    """Lineage-node timestamp (s, ms or ISO string) -> ms since epoch."""
    if v is None:
        return None
    try:
        f = float(v)
        return int(f * 1000) if f < 1e11 else int(f)
    except (TypeError, ValueError):
        return ms(str(v))


class DSU:
    def __init__(self):
        self.p: dict[int, int] = {}

    def find(self, x: int) -> int:
        p = self.p
        p.setdefault(x, x)
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


def load_ops(store: str, t_lo: int) -> pd.DataFrame:
    """One row per op after t_lo: op, ts, user, before/after roots, kind."""
    # Change-log root lists are LINEAGE-RELATIVE: a split's after_root_ids holds
    # only the piece on the crawled root's own lineage (verified 2026-12-04: op
    # 2833717 lists 1 after-root, its details list 2). Union every row of the
    # same op here; main() then takes after-roots from the op details' `roots`.
    cl = ds.dataset(os.path.join(store, "changelog"), format="parquet").to_table(
        columns=["operation_id", "timestamp", "user_id", "before_root_ids",
                 "after_root_ids", "is_merge"]).to_pandas()
    cl["ts"] = pd.to_numeric(cl["timestamp"])
    cl = cl[cl["ts"] > t_lo]
    acc: dict[int, dict] = {}
    for o, t, u, b, a, m in zip(cl["operation_id"], cl["ts"], cl["user_id"],
                                cl["before_root_ids"], cl["after_root_ids"], cl["is_merge"]):
        r = acc.setdefault(int(o), {"op": int(o), "ts": int(t), "user": str(u), "before": set(),
                                    "after": set(), "is_merge": str(m) == "True", "src": "changelog"})
        r["before"].update(ids(b)); r["after"].update(ids(a))
    rows = [{**r, "before": sorted(r["before"]), "after": sorted(r["after"])} for r in acc.values()]
    known = {r["op"] for r in rows}
    # Lineage-only history (roots whose change-log endpoint 500s): node.operation_id
    # created that node; its parents are the op's before-roots.
    lin_dir = os.path.join(store, "lineage")
    n_lin, n_flip = 0, 0
    if os.path.isdir(lin_dir):
        for rec in ds.dataset(lin_dir, format="parquet").to_table(columns=["raw_json"]).to_pylist():
            g = json.loads(rec["raw_json"])
            nodes = {int(n["id"]): n for n in g.get("nodes", [])}
            tms = {nid: to_ms(n.get("timestamp")) for nid, n in nodes.items()}
            links = [(int(l["source"]), int(l["target"])) for l in g.get("links", [])]
            # Link direction is not documented: orient parent -> child by time.
            fwd = [tms.get(s) is not None and tms.get(t) is not None and tms[s] <= tms[t]
                   for s, t in links]
            if links and np.mean(fwd) < 0.5:
                links = [(t, s) for s, t in links]
                n_flip += 1
            parents = defaultdict(list)
            for s, t in links:
                parents[t].append(s)
            by_op = defaultdict(list)
            for nid, n in nodes.items():
                if n.get("operation_id") is not None:
                    by_op[int(n["operation_id"])].append(nid)
            for op, after in by_op.items():
                ts = tms.get(after[0])
                if op in known or ts is None or ts <= t_lo:
                    continue
                before = sorted({p for a in after for p in parents.get(a, [])})
                rows.append({"op": op, "ts": ts, "user": "", "before": before, "after": after,
                             "is_merge": len(before) > 1, "src": "lineage"})
                known.add(op)
                n_lin += 1
    print(f"[bank] ops after T_lo: {len(rows)} (lineage-only {n_lin}; lineage graphs re-oriented {n_flip})", flush=True)
    return pd.DataFrame(rows)


def load_details(store: str, op_ids: set[int]) -> dict[int, dict]:
    out = {}
    tab = ds.dataset(os.path.join(store, "ops"), format="parquet").to_table(
        columns=["operation_id", "added_edges", "removed_edges", "source_coords", "sink_coords",
                 "raw_json"])
    for r in tab.to_pylist():
        op = int(r["operation_id"])
        if op not in op_ids:
            continue
        def j(k):
            v = r[k]
            return json.loads(v) if v and v != "null" else None
        roots = json.loads(r["raw_json"]).get("roots") if r["raw_json"] else None
        out[op] = {"added": j("added_edges") or [], "removed": j("removed_edges") or [],
                   "pts": [p for k in ("source_coords", "sink_coords") for p in (j(k) or [])],
                   # all roots the op created (complete, unlike the change log)
                   "after": [int(x) for x in roots] if roots else None}
    return out


def roots_at(cg, svs: np.ndarray, t_ms: int | None, chunk: int = 50_000) -> dict[int, int]:
    """sv -> root at t_ms; t_ms=None -> LATEST roots (the public graph ends at v783)."""
    ts = None if t_ms is None else pd.Timestamp(t_ms, unit="ms", tz="UTC").to_pydatetime()
    out = {}
    for i in range(0, len(svs), chunk):
        part = svs[i:i + chunk]
        for k in range(5):
            try:
                r = cg.get_roots(part) if ts is None else cg.get_roots(part, timestamp=ts)
                break
            except Exception as e:  # noqa: BLE001 — transient server errors; back off
                if k == 4:
                    raise
                print(f"[bank] get_roots retry {k}: {str(e)[:80]}", flush=True)
                time.sleep(2 ** k)
        out.update(zip(part.tolist(), np.asarray(r).tolist()))
        if (i // chunk) % 10 == 0 or i + chunk >= len(svs):
            print(f"[bank] get_roots @{'latest' if ts is None else ts.date()} "
                  f"{min(i + chunk, len(svs))}/{len(svs)}", flush=True)
    return out


def presence(det: dict, is_merge: bool, r2: dict[int, int]) -> bool | None:
    """Is this op's error present given sv->root map r2? None = no edges to judge."""
    if is_merge:
        pairs = det["added"]
        if not pairs:
            return None
        return np.mean([r2.get(int(a)) != r2.get(int(b)) for a, b in pairs]) >= 0.5
    pairs = det["removed"]
    if not pairs:
        return None
    return np.mean([r2.get(int(a)) == r2.get(int(b)) for a, b in pairs]) >= 0.5


LEAK_TOL = 0.002   # fraction of a shown m630 object allowed outside its unit (label noise)


def render_check(sites: pd.DataFrame, v783_sets: dict[int, set], half_um: float,
                 workers: int) -> pd.DataFrame:
    """Per site, read m630 + m783 labels (16 nm, one section) around the site and
    test what flipping its unit shows:
      on_unit  the site's edit points land on the unit's v783 objects
      leak     share of the unit's m630 objects lying OUTSIDE the unit (must be ~0:
               otherwise the flip shows cut geometry)
      visible  the v630 and v783 partitions differ in the window (a real error
               shows up: >=2 v630 pieces -> one object, or one -> >=2)
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from cloudvolume import CloudVolume
    local = threading.local()

    def vols():
        if not hasattr(local, "v"):
            local.v = {v: CloudVolume(f"precomputed://gs://flywire_v141_m{v}", use_https=True,
                                      progress=False, mip=0, fill_missing=True) for v in (630, 783)}
        return local.v

    def one(r) -> dict:
        out = {"site_id": int(r.site_id), "on_unit": False, "leak": 1.0, "visible": False,
               "render_ok": False}
        try:
            pts = np.array(json.loads(r.points_nm), float)
            ctr = np.array([pts[:, 0].mean(), pts[:, 1].mean()])
            half = half_um * 1000
            lo = ((ctr - half) / 16).astype(int); n = int(2 * half / 16)
            # 3D slab over the points' own sections (<= 8): every point is tested
            # at ITS z. A single median section mis-tested 44% of sites (points
            # 1-2 sections off land beside thin neurites), and chunks are 64
            # sections deep, so the slab costs no extra download.
            zs = np.round(pts[:, 2] / 40).astype(int)
            z0 = int(np.median(zs)); z_lo = max(int(zs.min()), z0 - 4); z_hi = min(int(zs.max()), z0 + 3)
            lab = {v: np.asarray(cv[lo[0]:lo[0] + n, lo[1]:lo[1] + n, z_lo:z_hi + 1])[..., 0]
                   for v, cv in vols().items()}
            U = np.isin(lab[783], list(v783_sets[int(r.unit_id)]))
            hits = []
            for p, zp in zip(pts, zs):
                x, y, k = int((p[0] / 16) - lo[0]), int((p[1] / 16) - lo[1]), int(zp - z_lo)
                if 0 <= x < n and 0 <= y < n and 0 <= k < U.shape[2]:
                    hits.append(bool(U[max(0, x - 2):x + 3, max(0, y - 2):y + 3, k].any()))
            out["on_unit"] = bool(hits) and float(np.mean(hits)) >= 0.5
            L630 = set(np.unique(lab[630][U]).tolist()) - {0}
            if L630:
                inL = np.isin(lab[630], list(L630))
                out["leak"] = float((inL & ~U).sum() / max(1, inL.sum()))
            pairs = set(zip(lab[630][U].tolist(), lab[783][U].tolist()))
            a2b, b2a = defaultdict(set), defaultdict(set)
            for a, b in pairs:
                a2b[a].add(b); b2a[b].add(a)
            out["visible"] = any(len(s) > 1 for s in a2b.values()) or any(len(s) > 1 for s in b2a.values())
            out["render_ok"] = out["on_unit"] and out["leak"] <= LEAK_TOL and out["visible"]
        except Exception as e:  # noqa: BLE001 — unreadable window: site fails the check
            out["error"] = str(e)[:120]
        return out

    rows = []
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(one, list(sites.itertuples()))):
            rows.append(res)
            if (i + 1) % 2000 == 0:
                print(f"[bank] render check {i + 1}/{len(sites)} ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    if "error" not in df:
        df["error"] = None
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", action="append", required=True,
                    help="raw edit store (repeatable: main crawl + closure crawls)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--t630-lo", default="2023-03-16T07:46:47Z",
                    help="lower bound of the v630 snapshot time (newest sampled v630 root)")
    ap.add_argument("--t630-hi", default="2023-03-31T00:11:28Z",
                    help="upper bound (earliest edit consuming a sampled v630 root)")
    ap.add_argument("--t630", default=None, help="exact v630 time if known (overrides bounds)")
    ap.add_argument("--eval-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--radius-um", type=float, default=5.0)
    ap.add_argument("--stability-scope", choices=("unit", "all"), default="unit",
                    help="which earlier edits break local stability (see criterion 2)")
    ap.add_argument("--cluster-um", type=float, default=1.0)
    ap.add_argument("--max-unit-ops", type=int, default=1000,
                    help="units with more edits than this are never flipped")
    ap.add_argument("--check-half-um", type=float, default=4.0,
                    help="half-width of the render-check window around each site")
    ap.add_argument("--check-workers", type=int, default=24)
    ap.add_argument("--session-min", type=float, default=30.0)
    ap.add_argument("--size-sample", type=int, default=2000)
    ap.add_argument("--datastack", default="flywire_fafb_public")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from caveclient import CAVEclient
    cg = CAVEclient(args.datastack).chunkedgraph
    t_lo = ms(args.t630 or args.t630_lo)
    t_hi = ms(args.t630 or args.t630_hi)

    ops = pd.concat([load_ops(s, t_lo) for s in args.store]).drop_duplicates("op").reset_index(drop=True)
    det = {}
    for s in args.store:
        det.update(load_details(s, set(ops["op"]) - set(det)))
    ops = ops[ops["op"].isin(list(det))].reset_index(drop=True)
    n_fixed = 0
    new_after = []
    for o, a in zip(ops["op"], ops["after"]):
        full = det[o]["after"]
        if full and set(full) != set(a):
            n_fixed += 1
        new_after.append(sorted(set(a) | set(full or [])))
    ops["after"] = new_after
    print(f"[bank] after-roots completed from op details for {n_fixed} ops", flush=True)
    print(f"[bank] ops with details: {len(ops)}", flush=True)

    # ---- criterion 1: presence at v630 (both window ends) ---------------------
    svs = np.array(sorted({int(x) for d in det.values() for e in (d["added"] + d["removed"])
                           for x in e}), dtype=np.uint64)
    print(f"[bank] edge supervoxels: {len(svs)}", flush=True)
    r_lo = roots_at(cg, svs, t_lo)
    r_hi = r_lo if t_hi == t_lo else roots_at(cg, svs, t_hi)
    r_now = roots_at(cg, svs, None)          # latest == v783 (public graph ends there)

    # ---- units: supervoxel-witnessed v630 <-> v783 object overlap -------------
    # Each edit supervoxel links its object at v630 (both window ends) to its
    # object now. Components of that graph are units whose two states cover the
    # same edited supervoxels. Built from supervoxels, not from change-log root
    # lists, which are lineage-relative and omit undo/redo edits (2026-12-04:
    # root-list units left 34% of units with foreign latest roots).
    dsu = DSU()
    for sv in svs.tolist():
        n = ("N", r_now.get(sv))
        dsu.union(("L", r_lo.get(sv)), n)
        dsu.union(("H", r_hi.get(sv)), n)
    op_svs = [[int(x) for e in det[o]["added"] + det[o]["removed"] for x in e] for o in ops["op"]]
    keep = [len(s) > 0 for s in op_svs]
    print(f"[bank] ops without edge supervoxels (dropped): {len(keep) - sum(keep)}", flush=True)
    ops = ops[keep].reset_index(drop=True)
    op_svs = [s for s, k in zip(op_svs, keep) if k]
    ops["unit"] = [hash(dsu.find(("N", r_now.get(s[0])))) & 0x7FFFFFFFFFFFFFFF for s in op_svs]
    ops["v783_of_op"] = [sorted({r_now.get(x) for x in s} - {None, 0}) for s in op_svs]
    ops["v630_of_op"] = [sorted({r_hi.get(x) for x in s} - {None, 0}) for s in op_svs]
    pres_lo = [presence(det[o], m, r_lo) for o, m in zip(ops["op"], ops["is_merge"])]
    pres_hi = [presence(det[o], m, r_hi) for o, m in zip(ops["op"], ops["is_merge"])]
    ops["present"] = [bool(a) and bool(b) for a, b in zip(pres_lo, pres_hi)]
    ops["ambiguous"] = [(a is None) or (b is None) or (bool(a) != bool(b))
                        for a, b in zip(pres_lo, pres_hi)]

    # ---- points (nm) ---------------------------------------------------------
    ops["pts"] = [np.asarray(det[o]["pts"], float).reshape(-1, 3) * CG_NM for o in ops["op"]]
    ops = ops[[len(p) > 0 for p in ops["pts"]]].reset_index(drop=True)

    # ---- criterion 5: same-session spatial clusters -> sites (within unit) ----
    cl_nm, sess_ms = args.cluster_um * 1000, args.session_min * 60_000
    # Grid hash keyed by (unit, user, cell): only ops sharing a unit and user in
    # neighbouring cluster-radius cells are compared, so cost stays linear even
    # for the giant units (largest ~42k ops once split after-roots are complete).
    d = DSU()
    cells = defaultdict(list)
    units_col, users, tss, ptss = (ops["unit"].tolist(), ops["user"].tolist(),
                                   ops["ts"].tolist(), ops["pts"].tolist())
    for i in range(len(ops)):
        d.find(i)
        for c in {tuple(x) for x in (ptss[i] // cl_nm).astype(int)}:
            cells[(units_col[i], users[i], c)].append(i)
    for (u, usr, c), members in cells.items():
        cand = set()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    cand.update(cells.get((u, usr, (c[0] + dx, c[1] + dy, c[2] + dz)), ()))
        for i in members:
            for j in cand:
                if j <= i or d.find(i) == d.find(j) or abs(tss[i] - tss[j]) > sess_ms:
                    continue
                if np.min(np.linalg.norm(ptss[i][:, None] - ptss[j][None], axis=2)) <= cl_nm:
                    d.union(i, j)
    ops["site"] = [hash((units_col[i], d.find(i))) & 0x7FFFFFFFFFFFFFFF for i in range(len(ops))]

    # ---- criterion 2: local stability (grid hash over all post-T edit points) -
    r_nm = args.radius_um * 1000
    # --stability-scope unit: only edits to the SAME unit count (what this error
    # looks like depends on its own unit's objects; neighbouring units are shown
    # in their own state and only selected objects are coloured). `all` counts
    # any nearby edit (the first pilot: 88% of sites failed).
    grid = defaultdict(list)
    for i, (p, t, s, u) in enumerate(zip(ops["pts"], ops["ts"], ops["site"], ops["unit"])):
        for q in p:
            grid[tuple((q // r_nm).astype(int))].append((u, t, s, q))

    # ---- criterion 3: reversal (edge add/remove history) ---------------------
    hist = defaultdict(list)            # edge -> [(ts, kind, site)]
    for o, t, s in zip(ops["op"], ops["ts"], ops["site"]):
        for kind in ("added", "removed"):
            for a, b in det[o][kind]:
                hist[(min(int(a), int(b)), max(int(a), int(b)))].append((t, kind, s))

    sites = []
    for sid, g in ops.groupby("site"):
        pts = np.concatenate(list(g["pts"]))
        t_fix = int(g["ts"].min())
        my_unit = g["unit"].iloc[0]
        unstable = False
        for q in pts:
            c = (q // r_nm).astype(int)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for (u2, t, s, q2) in grid.get((c[0] + dx, c[1] + dy, c[2] + dz), ()):
                            if args.stability_scope == "unit" and u2 != my_unit:
                                continue
                            if s != sid and t < t_fix and np.linalg.norm(q - q2) <= r_nm:
                                unstable = True
                                break
                        if unstable: break
                    if unstable: break
                if unstable: break
            if unstable: break
        reversed_ = False
        for o, t_op in zip(g["op"], g["ts"]):
            for kind, inv in (("added", "removed"), ("removed", "added")):
                for a, b in det[o][kind]:
                    for (t2, k2, s2) in hist[(min(int(a), int(b)), max(int(a), int(b)))]:
                        if s2 != sid and t2 > t_op and k2 == inv:
                            reversed_ = True
        ctr = pts.mean(0)
        present = bool(g["present"].any())
        ambiguous = bool(g["ambiguous"].any())
        status = ("evident" if present and not ambiguous and not unstable and not reversed_
                  else "absent" if (not present and not ambiguous) else "neutral")
        sites.append({
            "site_id": int(sid), "unit_id": int(g["unit"].iloc[0]),
            "op_ids": json.dumps([int(x) for x in g["op"]]),
            "kind": "merge" if g["is_merge"].mean() >= 0.5 else "split",
            "n_ops": len(g), "t_fix_ms": t_fix,
            "points_nm": json.dumps(np.round(pts).astype(int).tolist()),
            "cx": float(ctr[0]), "cy": float(ctr[1]), "cz": float(ctr[2]),
            "spread_nm": float(np.max(np.linalg.norm(pts - ctr, axis=1))),
            "present": present, "ambiguous": ambiguous, "stable": not unstable,
            "kept": not reversed_, "status": status,
            "before": json.dumps(sorted({r for b in g["before"] for r in b})),
            "after": json.dumps(sorted({r for a in g["after"] for r in a})),
            "lineage_only": bool((g["src"] == "lineage").any()),
        })
    sites = pd.DataFrame(sites)
    print(f"[bank] sites: {len(sites)} status={sites['status'].value_counts().to_dict()}", flush=True)

    # ---- units table, flip eligibility, stratified 80/20 split ---------------
    units = []
    by_unit = {u: g for u, g in ops.groupby("unit")}
    for u, g in sites.groupby("unit_id"):
        shown = g[g["status"] != "absent"]
        uo = by_unit[u]
        v630 = sorted({r for lst in uo["v630_of_op"] for r in lst})
        v783 = sorted({r for lst in uo["v783_of_op"] for r in lst})
        units.append({
            "unit_id": int(u), "n_sites": len(g), "n_evident": int((g["status"] == "evident").sum()),
            "n_ops": len(uo),
            # giant units (cross-neuron chains of split pieces) would flip tens
            # of thousands of errors at once: never shown in the error state.
            # Final eligibility also needs every site to pass render_check().
            "flip_eligible": bool(len(uo) <= args.max_unit_ops and len(shown) > 0
                                  and (shown["status"] == "evident").all()),
            "merge_frac": float((g["kind"] == "merge").mean()),
            "cx": float(g["cx"].mean()), "cy": float(g["cy"].mean()), "cz": float(g["cz"].mean()),
            # v783_roots is EXACT (the public graph ends at v783) and is the
            # flip key: voxel -> m783 label -> unit -> show m630 or m783 label.
            # v630_roots depends on the uncertain v630 time and is only
            # indicative; rendering reads the real v630 objects from m630.
            "v630_roots_approx": json.dumps(v630), "v783_roots": json.dumps(v783),
        })
    units = pd.DataFrame(units)

    # ---- render check: what the flip actually shows at every candidate site --
    cand_units = set(units.loc[units["flip_eligible"], "unit_id"])
    v783_sets = {int(u): set(json.loads(v)) for u, v in zip(units["unit_id"], units["v783_roots"])}
    cand_sites = sites[sites["unit_id"].isin(cand_units) & (sites["status"] == "evident")]
    checks = render_check(cand_sites, v783_sets, args.check_half_um, args.check_workers)
    sites = sites.merge(checks, on="site_id", how="left")
    for col in ("on_unit", "visible", "render_ok"):      # NaN for unchecked sites
        sites[col] = sites[col].astype("boolean")
    bad_units = set(sites.loc[sites["unit_id"].isin(cand_units) & (sites["status"] == "evident")
                              & ~sites["render_ok"].fillna(False).astype(bool), "unit_id"])
    units["render_ok"] = ~units["unit_id"].isin(bad_units)
    units["flip_eligible"] = units["flip_eligible"] & units["render_ok"]
    c = checks
    print(f"[bank] render check: sites {len(c)} ok {int(c['render_ok'].sum())} | on_unit {int(c['on_unit'].sum())} "
          f"no_leak {int((c['leak'] <= LEAK_TOL).sum())} visible {int(c['visible'].sum())} | "
          f"candidate units {len(cand_units)} -> eligible {int(units['flip_eligible'].sum())}", flush=True)
    rng = np.random.default_rng(args.seed)
    cell = 100_000.0  # 100 um location strata
    units["stratum"] = (pd.cut(units["n_evident"], [-1, 0, 1, 3, 10, 10**6], labels=False).astype(str)
                        + "|" + (units["merge_frac"] >= 0.5).astype(int).astype(str)
                        + "|" + (units["cx"] // cell).astype(int).astype(str)
                        + "," + (units["cy"] // cell).astype(int).astype(str)
                        + "," + (units["cz"] // cell).astype(int).astype(str))
    units["split"] = "train"
    for _, g in units.groupby("stratum"):
        idx = rng.permutation(g.index.to_numpy())
        # randomized rounding keeps the global eval fraction exact in expectation
        k = int(np.floor(len(idx) * args.eval_frac + rng.random()))
        units.loc[idx[:k], "split"] = "eval"
    sites = sites.merge(units[["unit_id", "split", "flip_eligible"]], on="unit_id")

    # ---- criterion 4 (sample): moved-piece size in L2 nodes -------------------
    samp = sites[sites["status"] == "evident"].sample(
        min(args.size_sample, int((sites["status"] == "evident").sum())), random_state=args.seed)
    sizes = {}
    for sid, kind, b, a in zip(samp["site_id"], samp["kind"], samp["before"], samp["after"]):
        cand = json.loads(b) if kind == "merge" else json.loads(a)
        try:
            ns = [len(cg.get_leaves(int(r), stop_layer=2)) for r in cand[:4]]
            sizes[int(sid)] = int(min(ns)) if ns else None
        except Exception:  # noqa: BLE001 — sample statistic only
            sizes[int(sid)] = None
    sites["moved_l2_sample"] = sites["site_id"].map(sizes)

    # ---- write + summary ------------------------------------------------------
    pq.write_table(pa.Table.from_pandas(sites, preserve_index=False), os.path.join(args.out, "sites.parquet"))
    pq.write_table(pa.Table.from_pandas(units, preserve_index=False), os.path.join(args.out, "units.parquet"))
    meta = {"store": args.store, "args": vars(args), "built": pd.Timestamp.now(tz="UTC").isoformat(),
            "coord_units": "points_nm / cx,cy,cz in nm", "snapshot_error": "m630", "snapshot_fixed": "m783"}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=2)

    print("\n== SUMMARY ==", flush=True)
    print(f"units {len(units)} | flip-eligible {int(units['flip_eligible'].sum())} "
          f"| split {units['split'].value_counts().to_dict()}", flush=True)
    for s in ("train", "eval"):
        u = units[units["split"] == s]; st = sites[sites["split"] == s]
        ev = st[(st["status"] == "evident") & st["flip_eligible"]]
        print(f"[{s}] units={len(u)} eligible={int(u['flip_eligible'].sum())} "
              f"evident_sites_in_eligible={len(ev)} kinds={ev['kind'].value_counts().to_dict()} "
              f"spread_nm_med={ev['spread_nm'].median():.0f}", flush=True)
    crit = sites.assign(fail_present=~sites["present"], fail_amb=sites["ambiguous"],
                        fail_stable=~sites["stable"], fail_kept=~sites["kept"])
    print("criterion failure counts:", {k: int(crit[k].sum()) for k in
                                        ("fail_present", "fail_amb", "fail_stable", "fail_kept")}, flush=True)
    ss = sites["moved_l2_sample"].dropna()
    if len(ss):
        print(f"moved-piece L2 (sample n={len(ss)}): q10={ss.quantile(.1):.0f} q25={ss.quantile(.25):.0f} "
              f"median={ss.median():.0f} q75={ss.quantile(.75):.0f}", flush=True)
    # spatial balance: eval share of evident sites per 100 um cell
    ev = sites[(sites["status"] == "evident") & sites["flip_eligible"]].copy()
    ev["cell"] = list(zip((ev["cx"] // cell).astype(int), (ev["cy"] // cell).astype(int), (ev["cz"] // cell).astype(int)))
    per = ev.groupby("cell")["split"].apply(lambda s: (s == "eval").mean())
    big = ev.groupby("cell").size()
    per = per[big >= 20]
    print(f"eval share per 100um cell (cells with >=20 sites, n={len(per)}): "
          f"mean={per.mean():.3f} sd={per.std():.3f} q05={per.quantile(.05):.3f} q95={per.quantile(.95):.3f}", flush=True)
    print("BANK_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
