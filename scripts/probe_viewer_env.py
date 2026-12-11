"""Step ONE production environment (every wrapper, DINO included) on a chosen
backend with a random policy, and say where the time goes.

    python scripts/probe_viewer_env.py --config configs/native_zmaxleft_v7.yaml --backend viewer

For the viewer backend it also reports how long steps waited for the view to
complete and what the incomplete ones were waiting for.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from ngllib_agent.env_build import build_env, load_config


def rss_report() -> dict:
    """Resident memory of this process and of its children (the viewer's
    fetch and mesh workers), in GB."""
    import psutil

    me = psutil.Process()
    kids = []
    for c in me.children(recursive=True):
        try:
            kids.append(c.memory_info().rss / 2 ** 30)
        except psutil.Error:
            pass
    kids.sort(reverse=True)
    return {"main_gb": round(me.memory_info().rss / 2 ** 30, 2), "children": len(kids),
            "children_gb": round(sum(kids), 2), "largest_children_gb": [round(k, 2) for k in kids[:4]]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--backend", default="viewer")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--step-timeout", type=float, default=None, help="viewer: wait at most this long per step")
    ap.add_argument("--rss-every", type=int, default=0, help="print process memory every this many steps")
    ap.add_argument("--no-prefetch-edits", action="store_true", help="viewer: as the training jobs run it")
    ap.add_argument("--viewer-settings", default=None, help="JSON for env.viewer_settings")
    ap.add_argument("--tracemalloc", action="store_true",
                    help="trace Python allocations: after a fifth of the steps and at the end, print what grew")
    ap.add_argument("--min-step-s", type=float, default=0.0,
                    help="space the steps at least this far apart (one env's interval in real training, "
                         "~0.25 s for 32 envs at 130 sps), so 'still loading' is measured at that cadence")
    ap.add_argument("--stacks-every", type=float, default=0.0,
                    help="dump every thread's stack to stderr this often (seconds): where a hang is")
    args = ap.parse_args()
    if args.stacks_every:
        import faulthandler
        import sys

        faulthandler.dump_traceback_later(args.stacks_every, repeat=True, file=sys.stderr)
    import logging

    logging.basicConfig(level=logging.INFO)
    cfg = load_config(args.config)
    cfg["env"]["backend"] = args.backend
    snap0 = None
    if args.tracemalloc:
        import tracemalloc

        tracemalloc.start(12)
    if args.no_wait:
        cfg["env"]["viewer_wait"] = False
    if args.viewer_settings:
        cfg["env"]["viewer_settings"] = json.loads(args.viewer_settings)
    if args.no_prefetch_edits:
        cfg["env"]["viewer_prefetch_edits"] = False
    if args.step_timeout is not None:
        cfg["env"]["viewer_step_timeout"] = args.step_timeout
    env = build_env(cfg)
    env.action_space.seed(args.seed)
    t0 = time.monotonic()
    _, info = env.reset(seed=args.seed)
    first_reset = time.monotonic() - t0
    prev = info.get("json_state")
    effects: dict = {}                       # what each kind of action DID to the viewer state
    names = {0: "move_to", 1: "rotate", 2: "zoom3d", 3: "select", 4: "zoom2d"}
    grid_cols = int(cfg["action"]["grid_cols"])
    r = getattr(env.unwrapped, "_renderer", None)
    step_ms, by_verb, resets, slow = [], {}, [], []
    sim_loading = sim_obs = 0
    last = time.perf_counter()
    for i in range(args.steps):
        a = env.action_space.sample()
        if args.min_step_s:
            time.sleep(max(0.0, args.min_step_s - (time.perf_counter() - last)))
        last = t0 = time.perf_counter()
        _, _, term, trunc, info = env.step(a)
        dt = (time.perf_counter() - t0) * 1000
        cur = info.get("json_state")
        if prev is not None and cur is not None:
            verb = int(a[0])
            key = names.get(verb, str(verb))
            if verb in (0, 3):                # which pane the click landed in
                key += "@section" if (int(a[1]) % grid_cols) < grid_cols // 2 else "@3d"
            e = effects.setdefault(key, {"n": 0, "moved": 0, "abs_dz": 0.0, "abs_dxy": 0.0, "selection_changed": 0,
                                         "added": 0, "hidden": 0})
            p0, p1 = np.asarray(prev["position"], float), np.asarray(cur["position"], float)
            d = p1 - p0
            vis = lambda st: {s for s in map(str, st.get("segments", [])) if not s.startswith("!")}   # noqa: E731
            e["n"] += 1
            e["moved"] += bool(np.abs(d).max() > 1e-6)
            e["abs_dz"] += abs(float(d[2]))
            e["abs_dxy"] += float(np.hypot(d[0], d[1]))
            e["selection_changed"] += list(map(str, prev.get("segments", []))) != list(map(str, cur.get("segments", [])))
            e["added"] += len(vis(cur) - vis(prev))
            e["hidden"] += len(vis(prev) - vis(cur))
        prev = cur
        if hasattr(r, "_pending"):          # the simulator: a 2D fetch or a mesh still in flight behind this frame
            sim_obs += 1
            sim_loading += bool(r._pending is not None or getattr(r, "_coarse_pending", None) is not None
                                or getattr(r, "_mesh_futs", None))
        step_ms.append(dt)
        by_verb.setdefault(int(a[0]), []).append(dt)
        if dt > 2000 and len(slow) < 12:
            hv = getattr(r, "hv", None)
            st = hv.viewer.state if hv is not None else {}
            slow.append({"step": i, "verb": int(a[0]), "ms": round(dt),
                         "position": [round(c) for c in st.get("position", [])],
                         "xs": st.get("crossSectionScale"), "proj": st.get("projectionScale"),
                         "segments": len(st.get("segments", []))})
        if term or trunc:
            t0 = time.monotonic()
            _, info = env.reset()
            prev = info.get("json_state")
            resets.append(time.monotonic() - t0)
        if args.tracemalloc and i + 1 == max(1, args.steps // 5):
            snap0 = tracemalloc.take_snapshot()
        if args.rss_every and (i + 1) % args.rss_every == 0:
            extra = {}
            hv = getattr(r, "hv", None)
            if hv is not None:
                v = hv.viewer
                extra = {"tiles_mb": round(v.tiles._bytes / 2 ** 20), "tile_luts": len(v._tile_roots),
                         "graph_cache": v.edits.cached_entries() if hasattr(v.edits, "cached_entries") else None,
                         "gl_meshes": len(getattr(v.gl, "_slots", ()) or ())}
            print("RSS " + json.dumps({"step": i + 1, **rss_report(), **extra}), flush=True)
    out = {
        "backend": args.backend, "steps": len(step_ms), "first_reset_s": round(first_reset, 1),
        "sps_stepping": round(1000 * len(step_ms) / sum(step_ms), 1),
        "step_ms": {"median": round(float(np.median(step_ms)), 1), "mean": round(float(np.mean(step_ms)), 1),
                    "p90": round(float(np.percentile(step_ms, 90)), 1), "p99": round(float(np.percentile(step_ms, 99)), 1),
                    "max": round(float(np.max(step_ms)))},
        "by_verb_mean_ms": {k: round(float(np.mean(v)), 1) for k, v in sorted(by_verb.items())},
        "by_verb_n": {k: len(v) for k, v in sorted(by_verb.items())},
        "resets": len(resets), "reset_s_median": round(float(np.median(resets)), 2) if resets else None,
        "timeouts": getattr(r, "timeouts", None), "timeout_kinds": getattr(r, "timeout_kinds", None),
        "min_step_s": args.min_step_s,
        "effects": {k: {"n": e["n"], "moved": round(e["moved"] / e["n"], 3),
                        "mean_abs_dz": round(e["abs_dz"] / e["n"], 1), "mean_abs_dxy": round(e["abs_dxy"] / e["n"], 1),
                        "selection_changed": round(e["selection_changed"] / e["n"], 3),
                        "added": round(e["added"] / e["n"], 3), "hidden": round(e["hidden"] / e["n"], 3)}
                    for k, e in sorted(effects.items())},
        "incomplete_fraction": (round(r.incomplete / max(1, r.observations), 3) if hasattr(r, "incomplete")
                                else round(sim_loading / max(1, sim_obs), 3) if sim_obs else None),
        "incomplete_kinds": ({k: round(c / max(1, r.observations), 3) for k, c in sorted(r.incomplete_kinds.items())}
                             if hasattr(r, "incomplete_kinds") else None),
        "wait_ms_per_step_by_kind": {k: round(1000 * v / len(step_ms), 1) for k, v in sorted(r.wait_by_kind.items())}
        if hasattr(r, "wait_by_kind") else None,
        "reset_s_max": round(float(np.max(resets)), 2) if resets else None,
        "wait_s_per_step": round(getattr(r, "wait_seconds", 0.0) / len(step_ms), 3) if r is not None else None,
        "slow_steps": slow,
    }
    if args.rss_every:
        # How much of the process is memory the C allocator has freed but kept?
        import ctypes

        before = rss_report()["main_gb"]
        t0 = time.perf_counter()
        released = ctypes.CDLL("libc.so.6").malloc_trim(0)
        print("TRIM " + json.dumps({"main_gb_before": before, "main_gb_after": rss_report()["main_gb"],
                                    "released": bool(released), "seconds": round(time.perf_counter() - t0, 3)}))
    if snap0 is not None:
        import tracemalloc

        snap1 = tracemalloc.take_snapshot()
        cur, peak = tracemalloc.get_traced_memory()
        print("TRACED " + json.dumps({"python_traced_gb": round(cur / 2 ** 30, 2), "peak_gb": round(peak / 2 ** 30, 2)}))
        for st in snap1.compare_to(snap0, "traceback")[:10]:
            frames = [f"{fr.filename.split('/')[-1]}:{fr.lineno}" for fr in st.traceback][-6:]
            print("GREW " + json.dumps({"mb": round(st.size_diff / 2 ** 20, 1), "count": st.count_diff, "at": frames}))
    hv = getattr(r, "hv", None)
    if hv is not None:
        out["engine_s"] = {k: round(v, 1) for k, v in hv.seconds.items()}
    print("RESULT " + json.dumps(out))
    env.close()


if __name__ == "__main__":
    main()
