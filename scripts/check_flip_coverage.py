"""Does a flip show anything the bank does not know about, and how biased is eval?

(1) UNEXPLAINED CHANGES. For random flipped objects in each phase, sample
windows along the object (vertices of its m783 mesh) and compare the
boundaries drawn in the error state (flip composite) with the fixed state
(m783), exactly, at 16 nm: a pixel edge where one state draws a boundary and
the other does not is a CHANGE. Every change should lie near a recorded edit.
Each window is classified by its changed pixels' distance to recorded site
points (any status, any unit): explained by a phase TARGET, explained only by
a recorded non-target, or UNEXPLAINED (changes > --far-um from every recorded
point -- e.g. edits the store lacks).

(2) EVAL BIAS. Eval target sites vs ALL errors present at v630 (non-absent
sites): merge/split mix, edits per unit, local recorded-site density.

    python scripts/check_flip_coverage.py --bank <bank> --tables <bank>/flip_tables_recovered
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd


def main() -> int:
    from cloudvolume import CloudVolume
    from scipy.spatial import cKDTree

    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--objects", type=int, default=150, help="flipped objects sampled per phase")
    ap.add_argument("--windows", type=int, default=12, help="windows per object")
    ap.add_argument("--half-um", type=float, default=2.0)
    ap.add_argument("--far-um", type=float, default=5.0)
    ap.add_argument("--min-px", type=int, default=20, help="changed pixels needed to count a window")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    sites = pd.read_parquet(os.path.join(args.bank, "sites.parquet"))
    units = pd.read_parquet(os.path.join(args.bank, "units.parquet"))
    pts_all, is_target = [], []
    tgt_ids = set(sites.loc[(sites["status"] == "evident") & sites["flip_eligible"].astype(bool), "site_id"])
    gpath = os.path.join(args.bank, "giant_recovery", "group_sites.parquet")
    if os.path.exists(gpath):
        gs = pd.read_parquet(gpath)
        tgt_ids |= set(gs.loc[(gs["role"] == "target") & gs["selected"].astype(bool), "site_id"])
    for sid, p in zip(sites["site_id"], sites["points_nm"]):
        q = np.array(json.loads(p), float)
        pts_all.append(q); is_target += [sid in tgt_ids] * len(q)
    pts_all = np.concatenate(pts_all); is_target = np.array(is_target)
    tree_all = cKDTree(pts_all * [1, 1, 1])
    tree_tgt = cKDTree(pts_all[is_target])
    print(f"[cov] recorded site points {len(pts_all)} (target {int(is_target.sum())})", flush=True)

    # ---------------- (2) eval bias ----------------
    present = sites[sites["status"] != "absent"].merge(
        units[["unit_id", "n_ops"]].rename(columns={"n_ops": "unit_ops"}), on="unit_id", how="left")
    ev = present[present["site_id"].isin(tgt_ids) & (present["split"] == "eval")]
    def density(df):
        c = np.array([[r.cx, r.cy, r.cz] for r in df.itertuples()])
        return np.array([len(tree_all.query_ball_point(x, 10_000)) for x in c])
    samp = present.sample(min(4000, len(present)), random_state=args.seed)
    print("\n== EVAL BIAS (eval targets vs all errors present at v630) ==", flush=True)
    for name, df in (("all_present_v630", samp), ("eval_targets", ev)):
        d = density(df.sample(min(2000, len(df)), random_state=args.seed))
        print(f"BIAS {name:18s} n={len(df):6d} merge={float((df['kind'] == 'merge').mean()):.2f} "
              f"unit_ops_median={float(df["unit_ops"].median()):.0f} unit_ops_p90={float(df["unit_ops"].quantile(.9)):.0f} "
              f"site_pts_within_10um_median={float(np.median(d)):.0f} p90={float(np.quantile(d, .9)):.0f}", flush=True)

    # ---------------- (1) unexplained changes ----------------
    local = threading.local()

    def vols():
        if not hasattr(local, "v"):
            local.v = {v: CloudVolume(f"precomputed://gs://flywire_v141_m{v}", use_https=True, progress=False,
                                      mip=0, fill_missing=True) for v in (630, 783)}
            local.mesh = CloudVolume("precomputed://gs://flywire_v141_m783", use_https=True, progress=False)
        return local.v

    def window(task):
        phase, obj, F, c = task
        try:
            v = vols()
            half = args.half_um * 1000
            lo = ((c[:2] - half) / 16).astype(int); n = int(2 * half / 16); z = int(c[2] / 40)
            l783 = np.asarray(v[783][lo[0]:lo[0] + n, lo[1]:lo[1] + n, z:z + 1])[..., 0, 0]
            l630 = np.asarray(v[630][lo[0]:lo[0] + n, lo[1]:lo[1] + n, z:z + 1])[..., 0, 0]
            inF = np.isin(l783, F)
            err = np.where(inF, l630, l783)              # the flip composite at the finest mip
            changed = np.zeros(err.shape, bool)
            for ax in (0, 1):
                de = np.diff(err, axis=ax) != 0
                df = np.diff(l783, axis=ax) != 0
                ch = (de != df)
                sl = [slice(None), slice(None)]; sl[ax] = slice(0, -1)
                changed[tuple(sl)] |= ch
            ys, xs = np.nonzero(changed)
            if len(xs) < args.min_px:
                return {"phase": phase, "cls": "no_change"}
            px = np.stack([(lo[0] + ys) * 16.0, (lo[1] + xs) * 16.0, np.full(len(xs), z * 40.0)], 1)
            far = args.far_um * 1000
            d_all, _ = tree_all.query(px)
            d_tgt, _ = tree_tgt.query(px)
            unexpl = int((d_all > far).sum())
            if unexpl >= args.min_px:
                return {"phase": phase, "cls": "unexplained", "px": unexpl, "at": px[d_all > far][0].round().tolist()}
            if int((d_tgt > far).sum()) >= args.min_px:
                return {"phase": phase, "cls": "explained_nontarget_only"}
            return {"phase": phase, "cls": "explained_target"}
        except Exception as e:  # noqa: BLE001
            return {"phase": phase, "cls": "error", "err": str(e)[:80]}

    tasks = []
    for phase in ("train", "eval"):
        with np.load(os.path.join(args.tables, f"{phase}.npz")) as z:
            F = np.asarray(z["flip"], np.uint64)
        objs = rng.choice(F, min(args.objects, len(F)), replace=False)
        vols()
        for o in objs:
            try:
                m = local.mesh.mesh.get(int(o), lod=2)
                m = m[int(o)] if hasattr(m, "get") or isinstance(m, dict) else m
                vv = np.asarray(m.vertices)
            except Exception:
                continue
            for c in vv[rng.choice(len(vv), min(args.windows, len(vv)), replace=False)]:
                tasks.append((phase, int(o), F, np.asarray(c, float)))
    print(f"\n[cov] windows {len(tasks)}", flush=True)
    res, t0 = [], time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(window, tasks)):
            res.append(r)
            if (i + 1) % 1000 == 0:
                print(f"[cov] {i + 1}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(res)
    print("\n== UNEXPLAINED CHANGES ==", flush=True)
    for phase, g in df.groupby("phase"):
        c = g["cls"].value_counts()
        changed = len(g) - int(c.get("no_change", 0)) - int(c.get("error", 0))
        print(f"COV {phase}: windows {len(g)} | with a change {changed} | {c.to_dict()}", flush=True)
        if changed:
            print(f"COV {phase}: unexplained share of changed windows = "
                  f"{int(c.get('unexplained', 0)) / changed:.3f}", flush=True)
    ex_rows = df[df["cls"] == "unexplained"].head(5)
    for r in ex_rows.itertuples():
        print(f"COV example unexplained ({r.phase}): {int(r.px)} px near nm {r.at}", flush=True)
    print("COVERAGE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
