"""Scripted oracle for the search task: is an error reachable through the action interface?

The oracle KNOWS where the nearest scored error is and tries to put the cursor
within the success radius using only the policy's six verbs, then declares. It
is greedy: each step it evaluates every click cell -- a 2D click's landing point
is exact arithmetic, a 3D click's is the renderer's own pick -- and takes the
one that ends nearest the target. When no click helps it reveals more geometry
(selects a segment visible in the 2D pane, widens the 3D view) and tries again.

This bounds the INTERFACE, not a model: if the oracle cannot reach an error in
the step budget, neither can any agent using these actions the same way. Its
failures are a lower bound only -- a smarter planner could do better.

    python scripts/oracle_flip_search.py --starts starts.json --out oracle.json [--max-steps 100] [--limit 20]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import yaml

VOX = np.array([4.0, 4.0, 40.0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/native_flip_search.yaml")
    ap.add_argument("--starts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--scroll", action="store_true", help="also use the scroll verb (action.verbs: 7)")
    args = ap.parse_args()

    import os
    cfg = yaml.safe_load(open(args.config))
    bank = os.path.dirname(cfg["search"]["sites"])
    cfg["search"]["phase"] = "eval"
    cfg["search"]["gate"] = os.path.join(bank, "final_eval.parquet")
    cfg["env"]["flip"]["table"] = os.path.join(bank, "eval_gated.npz")
    cfg["env"]["flip"]["mesh_dir"] = os.path.join(bank, "meshes_eval_gated")
    cfg["obs"] = {**cfg.get("obs", {}), "mode": "raw"}
    cfg["env"].update(left_pane=True, right_pane=True, image_size=None, capture_scale=0.5,
                      max_episode_steps=args.max_steps, reset_ahead=False, stagger_first_episode=False)
    cfg.setdefault("reward", {})["declare_terminates"] = True
    cfg["action"]["verbs"] = 7 if args.scroll else 6

    from ngllib.simulator.pane2d import CSS_PANE, PANEL_CX_CLICK, PANEL_CY_CLICK
    from ngllib_agent.env_build import action_spec_from_config, build_env
    from ngllib_agent.search import TargetIndex, load_targets
    from ngllib_agent.wrappers.action import cell_to_pixel
    spec = action_spec_from_config(cfg["action"])
    _, pts, _ = load_targets(cfg["search"]["sites"], cfg["search"]["gate"], "eval")
    index = TargetIndex(pts)
    eps_nm = float(cfg["reward"].get("eps_um", 1.0)) * 1000.0
    env = build_env(cfg)
    ren = env.unwrapped._renderer
    cells = [(c, *cell_to_pixel(c, spec)) for c in range(spec.num_cells)]
    r0, z0 = spec.rotation_bins_per_axis // 2, spec.zoom_bins // 2
    centre_2d = min((t for t in cells if t[1] < CSS_PANE),
                    key=lambda t: (t[1] - PANEL_CX_CLICK) ** 2 + (t[2] - PANEL_CY_CLICK) ** 2)[0]

    def act(verb, cell=0, zoom=z0):
        return np.asarray([verb, cell, r0, r0, r0, zoom], dtype=np.int64)

    def dist(pos_vox, target_nm):
        return float(np.linalg.norm(np.asarray(pos_vox, float) * VOX - target_nm))

    starts = json.load(open(args.starts))
    if args.limit:
        starts = starts[:args.limit]
    results = []
    for s in starts:
        obs, info = env.reset(seed=0, options={"state": s["state"], "task_info": dict(s["task_info"])})
        p0 = np.asarray(info["json_state"]["position"], float) * VOX
        target = pts[index.nearest(p0)[1]]                    # the nearest scored edit point at the start
        d = dist(info["json_state"]["position"], target)
        rec = dict(id=s["id"], start_um=d / 1000, steps=0, reached_step=None, success=False, min_um=d / 1000,
                   counts=dict(click2d=0, click3d=0, select=0, zoom=0, wait=0, scroll=0))
        tried_select, stuck, wait = set(), 0, 0
        for step in range(1, args.max_steps + 1):
            st = ren._state
            pos, xs = np.asarray(st["position"], float), float(st["crossSectionScale"])
            d = dist(pos, target)
            if d <= 0.9 * eps_nm:                             # inside the radius with a margin: declare
                _, reward, term, trunc, info = env.step(act(5))
                rec.update(steps=step, reached_step=step - 1, success=bool(reward > 0), final_um=d / 1000)
                break
            best = (d, None, None)
            for c, x, y in cells:
                if x < CSS_PANE:
                    new, kind = [pos[0] + (x - PANEL_CX_CLICK) * xs, pos[1] + (y - PANEL_CY_CLICK) * xs, pos[2]], "click2d"
                else:
                    new, kind = ren._pick_3d_world(x, y), "click3d"
                    if new is None:
                        continue
                nd = dist(new, target)
                if nd < best[0]:
                    best = (nd, c, kind)
            if args.scroll:      # scrolling over the 2D pane changes z by n sections, nothing else
                for n in (-4, -3, -2, -1, 1, 2, 3, 4):
                    nd = dist([pos[0], pos[1], pos[2] + n], target)
                    if nd < best[0]:
                        best = (nd, n, "scroll")
            if best[2] == "scroll" and best[0] < d - 30.0:
                a, kind, stuck = act(6, centre_2d, zoom=z0 + best[1]), "scroll", 0
            elif best[1] is not None and best[0] < d - 30.0:
                a, kind, stuck = act(0, best[1]), best[2], 0
            elif wait > 0:                                    # a mesh just requested: give it a step to arrive
                a, kind, wait = act(2), "wait", wait - 1
            else:
                # no click gets closer: reveal more geometry. Prefer a segment in the 2D pane
                # that is not selected yet, nearest the pane centre; else widen the 3D view.
                pick = None
                for c, x, y in sorted((t for t in cells if t[1] < CSS_PANE),
                                      key=lambda t: (t[1] - PANEL_CX_CLICK) ** 2 + (t[2] - PANEL_CY_CLICK) ** 2):
                    rid = ren._segment_under_2d(x, y)
                    if rid and str(rid) not in tried_select and str(rid) not in [str(v) for v in st["segments"]]:
                        pick = (c, str(rid))
                        break
                if pick is not None and stuck < 6:
                    tried_select.add(pick[1])
                    a, kind, wait = act(3, pick[0]), "select", 2
                else:
                    a, kind = act(2, zoom=min(z0 + 4, spec.zoom_bins - 1)), "zoom"
                stuck += 1
            rec["counts"][kind] += 1
            _, reward, term, trunc, info = env.step(a)
            nd = dist(info["json_state"]["position"], target)
            rec["min_um"] = min(rec["min_um"], nd / 1000)
            rec.update(steps=step, final_um=nd / 1000)
            if term or trunc:
                break
        results.append(rec)
        print(f"ORACLE {rec['id']}: start {rec['start_um']:.1f} um -> min {rec['min_um']:.2f} um, final {rec.get('final_um', float('nan')):.2f} um, "
              f"steps {rec['steps']}, success={rec['success']} {rec['counts']}", flush=True)
        json.dump(results, open(args.out, "w"), indent=1)
    env.close()
    ok = [r for r in results if r["success"]]
    print(f"ORACLE_DONE reached+declared {len(ok)}/{len(results)}; steps to reach (successes): "
          f"median {np.median([r['reached_step'] for r in ok]) if ok else float('nan')}, "
          f"max {max([r['reached_step'] for r in ok]) if ok else float('nan')}", flush=True)


if __name__ == "__main__":
    main()
