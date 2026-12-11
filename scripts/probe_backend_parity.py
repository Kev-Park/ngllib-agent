"""Do the viewer backend and the simulator draw the SAME state the same way?

Takes episode start states from the production reset provider, shows each on
both renderers, waits until each is complete, and compares the two frames
pane by pane: mean absolute pixel difference, and for the 3D pane the overlap
(IoU) of what is not background. Saves the pairs side by side.

    python scripts/probe_backend_parity.py --config configs/native_zmaxleft_v7.yaml --out parity_out
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from ngllib_agent.env_build import build_env, load_config


def settle(renderer, seconds: float):
    """Observe until two frames a moment apart agree (everything has loaded)."""
    t0 = time.monotonic()
    state, last = renderer.observe()
    while time.monotonic() - t0 < seconds:
        time.sleep(0.5)
        state, frame = renderer.observe()
        if np.array_equal(frame, last) and time.monotonic() - t0 > 3:
            break
        last = frame
    return state, last


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--states", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from PIL import Image

    os.makedirs(args.out, exist_ok=True)
    envs = {}
    for backend in ("viewer", "simulator"):
        cfg = load_config(args.config)
        cfg["env"]["backend"] = backend
        cfg["env"]["viewer_wait"] = True
        envs[backend] = build_env(cfg)
    rows = []
    for k in range(args.states):
        _, info = envs["viewer"].reset(seed=args.seed + k)
        state = info["json_state"]
        rv = envs["viewer"].unwrapped._renderer
        rs = envs["simulator"].unwrapped._renderer
        if k == 0:
            envs["simulator"].reset(seed=args.seed)          # opens the backend
        rs.reset_to(state)
        # A second look: the first action of an episode often moves the 3D camera.
        for tag, st in (("start", state), ("zoomed", {**state, "projectionScale": float(state["projectionScale"]) * 2.0})):
            if tag == "zoomed":
                rv.set_state(st)
                rs.set_state(st)
            _, fv = settle(rv, 30)
            _, fs = settle(rs, 30)
            h, w = fv.shape[:2]
            half = w // 2
            row = {"state": k, "view": tag, "position": [round(float(c)) for c in st["position"]],
                   "projectionScale": round(float(st["projectionScale"]), 1), "segments": len(st.get("segments", []))}
            for name, sl in (("section", slice(0, half)), ("3d", slice(half, w))):
                a, b = fv[:, sl].astype(np.int16), fs[:, sl].astype(np.int16)
                row[f"{name}_mean_abs_diff"] = round(float(np.abs(a - b).mean()), 1)
                if name == "3d":
                    ma, mb = a.max(axis=2) > 12, b.max(axis=2) > 12
                    union = (ma | mb).sum()
                    row["3d_iou"] = round(float((ma & mb).sum() / union), 3) if union else None
                    row["3d_filled_viewer"], row["3d_filled_simulator"] = round(float(ma.mean()), 3), round(float(mb.mean()), 3)
            v = rv.hv.viewer                      # why a mesh is or is not on screen
            ids = v._draw_ids()[0]
            row["viewer_meshes"] = {m[-6:]: {"on_gpu": bool(v.gl.has_mesh(m)), "level": v._mesh_level.get(m),
                                             "loading": m in v._mesh_futs, "failed": m in v._mesh_failed,
                                             "indices": (v.gl._vaos.get(m) or (None, None))[1]} for m in ids}
            row["simulator_meshes"] = {m[-6:]: (rs._renderer._vaos.get(m) or (None, None))[1] for m in ids}
            rows.append(row)
            print("PARITY " + json.dumps(row), flush=True)
            Image.fromarray(np.concatenate([fv, fs], axis=0)).save(
                os.path.join(args.out, f"parity_{k}_{tag}.png"))    # viewer on top, simulator below
    keys = [k for k in rows[0] if k.endswith("diff") or k == "3d_iou"]
    print("SUMMARY " + json.dumps({k: round(float(np.mean([r[k] for r in rows if r[k] is not None])), 3) for k in keys}))
    for e in envs.values():
        e.close()


if __name__ == "__main__":
    main()
