"""Interaction-latency A/B of Neuroglancer builds: what does rl-recording cost?

Each trial launches a fresh headless Chromium on the GPU, loads the same FlyWire
graphene scene from one viewer build, and replays a fixed proofreading-like
session: z-scroll and pan in the 2D pane, rotate and zoom in 3D, double-click
selects. The page records every animation frame, long task and slow Event
Timing entry; Python records how long Chrome takes to acknowledge each
synthetic input. Arms run interleaved (rotated per trial) so node and network
drift hit all of them alike.

The launch deliberately differs from ChromeRenderer: vsync and the frame-rate
limit stay ON so animation frames tick at display rate, as on a proofreader's
screen. ChromeRenderer uncaps them for RL throughput, which makes frame
timing meaningless.

An arm is NAME=DIST[:record]; `:record` seeds localStorage["recording"]="true",
the switch the rl-recording build reads at startup.

    uv run --no-sync python scripts/bench_viewer_recording.py \
        --arm base=/scratch/kp0374/ngl_rec_bench/dist_base \
        --arm rl=/scratch/kp0374/ngl_rec_bench/dist_rl \
        --arm rl_rec=/scratch/kp0374/ngl_rec_bench/dist_rl:record \
        --trials 6 --out bench_viewer_recording.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from ngllib.auth import read_cave_token
from ngllib.chrome import auth_server_for, cave_storage_state, viewer_provenance
from ngllib.dataset import state_to_url
from ngllib.viewer_server import serve

APP = "https://prodv1.flywire-daf.com"
W, H = 1920, 1080
C2D = (480, 600)    # centre of the 2D (xy) pane in the xy-3d layout
C3D = (1440, 600)   # centre of the 3D pane
HZ = 60.0

SCENE = {
    "dimensions": {"x": [4e-9, "m"], "y": [4e-9, "m"], "z": [4e-8, "m"]},
    "position": [174232.0, 68224.0, 3870.0],
    "crossSectionScale": 1.0,
    "projectionOrientation": [-0.3, 0.2, 0.0, 0.93],
    "projectionScale": 20000.0,
    "layers": [
        {"type": "image", "source": "precomputed://gs://flywire_em/aligned/v1", "name": "EM"},
        {"type": "segmentation",
         "source": f"graphene://middleauth+{APP}/segmentation/1.0/flywire_public",
         "segments": ["720575940595846828"], "name": "seg"},
    ],
    "showDefaultAnnotations": False,
    "layout": "xy-3d",
}
SEED_ROOTS = "/scratch/kp0374/flywire_edit_store/seed_roots.parquet"  # v783 roots


def make_scene(args) -> dict:
    """The benchmark scene: one neuron by default, or a working-proofreader-sized
    state. The size matters because the recorder serializes the WHOLE state on
    every input. Visible segments load full meshes; hidden ("!id") ones only sit
    in the state, like segments a proofreader has toggled off; the local point
    annotations with notes are serialized inline, as in a FlyWire session.
    Deterministic, so every arm gets the identical scene."""
    scene = json.loads(json.dumps(SCENE))
    n_vis, n_hid = args.visible_segments, args.hidden_segments
    if n_vis or n_hid:
        import pandas as pd

        roots = pd.read_parquet(args.roots_parquet)["root_id"].astype(str).tolist()
        pick = np.random.default_rng(0).choice(len(roots), n_vis + n_hid, replace=False)
        ids = [roots[i] for i in pick]
        scene["layers"][1]["segments"] += ids[:n_vis] + ["!" + r for r in ids[n_vis:]]
    if args.annotations:
        rng = np.random.default_rng(1)
        pos = np.asarray(scene["position"])
        notes = ["merger?", "missing branch", "check soma", "split here", "glia contact", "ok"]
        scene["layers"].append({
            "type": "annotation", "name": "notes", "source": "local://annotations",
            "annotations": [{
                "type": "point", "id": f"{int(rng.integers(1 << 62)):016x}",
                "point": (pos + rng.uniform([-8000, -8000, -150], [8000, 8000, 150])).round(1).tolist(),
                "description": f"{notes[i % len(notes)]} #{i}",
            } for i in range(args.annotations)],
        })
    return scene

INSTRUMENT = """(() => {
  const B = window.__bench = {frames: [], marks: [], longtasks: [], events: []};
  const loop = (t) => { B.frames.push(t); requestAnimationFrame(loop); };
  requestAnimationFrame(loop);
  B.mark = (name) => B.marks.push([name, performance.now()]);
  try {
    new PerformanceObserver((l) => { for (const e of l.getEntries())
      B.longtasks.push([e.startTime, e.duration]); })
      .observe({type: 'longtask', buffered: true});
  } catch (e) {}
  try {
    new PerformanceObserver((l) => { for (const e of l.getEntries())
      B.events.push([e.name, e.startTime, e.duration]); })
      .observe({type: 'event', durationThreshold: 16, buffered: true});
  } catch (e) {}
})();"""

RENDERER_PROBE = """() => {
  const gl = document.createElement('canvas').getContext('webgl2');
  if (!gl) return 'no-webgl2';
  const ext = gl.getExtension('WEBGL_debug_renderer_info');
  return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
}"""

STORAGE_PROBE = """() => {
  let keys = 0, chars = 0, hist = 0;
  for (let i = 0; i < localStorage.length; i++) {
    const k = localStorage.key(i), v = localStorage.getItem(k) || '';
    keys++; chars += k.length + v.length;
    if (k.startsWith('history_state_')) hist++;
  }
  return {keys, bytes_utf16: 2 * chars, history_states: hist,
          heap_mb: performance.memory ? performance.memory.usedJSHeapSize / 1e6 : null};
}"""


class Session:
    """The scripted proofreading session, paced at display rate."""

    def __init__(self, page):
        self.page = page
        self.ack_ms: list[tuple[str, float]] = []
        self.phase = "load"

    def mark(self, name: str) -> None:
        self.phase = name
        self.page.evaluate("(n) => window.__bench.mark(n)", name)

    def _timed(self, fn, *args) -> None:
        t0 = time.perf_counter()
        fn(*args)
        self.ack_ms.append((self.phase, (time.perf_counter() - t0) * 1000.0))

    def _paced(self, n: int, hz: float, step) -> None:
        t_next = time.perf_counter()
        for i in range(n):
            step(i)
            t_next += 1.0 / hz
            delay = t_next - time.perf_counter()
            if delay > 0:
                time.sleep(delay)

    def drag(self, centre, radius: float, secs: float = 1.0, turns: float = 0.75) -> None:
        m = self.page.mouse
        cx, cy = centre
        n = int(secs * HZ)
        self._timed(m.move, cx + radius, cy)
        self._timed(m.down)

        def step(i):
            a = 2 * np.pi * turns * (i + 1) / n
            self._timed(m.move, cx + radius * np.cos(a), cy + radius * np.sin(a))

        self._paced(n, HZ, step)
        self._timed(m.up)

    def wheel(self, centre, ticks: int, hz: float = 15.0) -> None:
        m = self.page.mouse
        m.move(*centre)
        half = ticks // 2
        self._paced(ticks, hz, lambda i: self._timed(m.wheel, 0, 100 if i < half else -100))

    def idle(self, secs: float) -> None:
        time.sleep(secs)

    def run(self, rounds: int) -> None:
        self.mark("idle")
        self.idle(3.0)
        for _ in range(rounds):
            self.mark("zscroll")
            self.wheel(C2D, 60)
            self.mark("pan2d")
            for k in range(5):
                self.drag(C2D, 120 + 20 * k)
            self.mark("rotate3d")
            for k in range(5):
                self.drag(C3D, 150 + 20 * k)
            self.mark("zoom3d")
            self.wheel(C3D, 30)
            self.mark("select")
            for k in range(6):
                self._timed(self.page.mouse.dblclick, C2D[0] - 150 + 60 * k, C2D[1] + 80)
                self.idle(0.5)
        self.mark("end")


def _pct(xs, q):
    return float(np.percentile(xs, q)) if len(xs) else float("nan")


def phase_stats(bench: dict, ack_ms: list[tuple[str, float]]) -> dict:
    """Per-phase frame, long-task, slow-event and input-ack statistics.
    Phases with the same name (one per round) are pooled."""
    frames = np.asarray(bench["frames"], dtype=np.float64)
    marks = bench["marks"]
    windows: dict[str, list[tuple[float, float]]] = {}
    for (name, t0), (_, t1) in zip(marks, marks[1:]):
        windows.setdefault(name, []).append((t0, t1))
    out = {}
    for name, wins in windows.items():
        iv, lt, ev, span = [], [], [], 0.0
        for t0, t1 in wins:
            span += t1 - t0
            f = frames[(frames >= t0) & (frames < t1)]
            iv.extend(np.diff(f).tolist())
            lt.extend(d for s, d in bench["longtasks"] if t0 <= s < t1)
            ev.extend(d for _, s, d in bench["events"] if t0 <= s < t1)
        acks = [ms for ph, ms in ack_ms if ph == name]
        out[name] = {
            "secs": span / 1000.0,
            "fps": len(iv) / (span / 1000.0) if span else float("nan"),
            "frame_p50": _pct(iv, 50), "frame_p95": _pct(iv, 95),
            "frame_p99": _pct(iv, 99), "frame_max": max(iv) if iv else float("nan"),
            "jank_frac": float(np.mean(np.asarray(iv) > 25.0)) if iv else float("nan"),
            "longtasks": len(lt),
            "tbt_ms_per_s": sum(max(0.0, d - 50.0) for d in lt) / (span / 1000.0) if span else 0.0,
            "slow_events": len(ev), "slow_event_p95": _pct(ev, 95),
            "ack_p50": _pct(acks, 50), "ack_p95": _pct(acks, 95), "ack_max": max(acks, default=float("nan")),
        }
    return out


def run_trial(pw, arm: dict, args) -> dict:
    origin = serve(Path(arm["dist"]))
    login_url = auth_server_for(APP)
    storage = cave_storage_state(origin, login_url, read_cave_token(), [APP])
    if arm["record"]:
        storage["origins"][0]["localStorage"].append({"name": "recording", "value": "true"})
    launch = dict(headless=True, args=[
        "--no-sandbox", "--disable-dev-shm-usage", "--disable-blink-features=AutomationControlled",
        "--use-gl=angle", "--use-angle=vulkan", "--enable-features=Vulkan"])
    if args.headless_mode == "new":
        launch["channel"] = "chromium"
    browser = pw.chromium.launch(**launch)
    errors: list[str] = []
    try:
        ctx = browser.new_context(viewport={"width": W, "height": H}, storage_state=storage)
        ctx.add_init_script(INSTRUMENT)
        page = ctx.new_page()
        page.on("pageerror", lambda e: errors.append(f"pageerror: {str(e)[:200]}"))
        page.on("console", lambda m: errors.append(f"console.error: {m.text[:200]}")
                if m.type == "error" else None)
        # Per-(host, status) response counts: proves the graphene layer actually
        # loaded (a 401/403 there would silently benchmark an empty viewer).
        http: dict[str, int] = {}

        def on_response(r):
            host = r.url.split("/")[2] if "://" in r.url else r.url[:30]
            if not host.startswith("127.0.0.1"):
                key = f"{host} {r.status}"
                http[key] = http.get(key, 0) + 1

        page.on("response", on_response)
        if args.cpu_throttle > 1:
            # Chrome's own slowdown of the renderer main thread (Lighthouse uses
            # 4x for a mid-tier device): the recorder's cost lands there.
            ctx.new_cdp_session(page).send(
                "Emulation.setCPUThrottlingRate", {"rate": args.cpu_throttle})
        gl = page.evaluate(RENDERER_PROBE)  # about:blank, same GPU process
        if "SwiftShader" in gl:
            # Software rendering makes every frame-time number meaningless
            # (job 7783551 on spockmk2-22-01: ~650 ms p95 frames, all arms).
            raise SystemExit(f"CPU rendering on this node ({gl}); exclude it and resubmit")
        t0 = time.perf_counter()
        page.goto(state_to_url(origin + "/", args.scene), timeout=120_000)
        page.wait_for_function("() => window.viewer && window.viewer.state", timeout=120_000)
        ready = None
        try:
            page.wait_for_function("() => window.viewer.isReady()", timeout=args.ready_timeout * 1000)
            ready = time.perf_counter() - t0
        except Exception:
            pass  # measure anyway; a slow load is data, not a failure
        sess = Session(page)
        sess.run(args.rounds)
        bench = page.evaluate("() => window.__bench")
        storage_end = page.evaluate(STORAGE_PROBE)
        storage_end["state_kb"] = page.evaluate(
            "() => JSON.stringify(window.viewer.state.toJSON()).length / 1000")
        return {
            "arm": arm["name"], "renderer": gl, "ready_s": ready,
            "phases": phase_stats(bench, sess.ack_ms), "storage": storage_end,
            "http": http, "n_errors": len(errors),
            "quota_errors": sum("quota" in e.lower() for e in errors),
            "errors_head": errors[:10],
        }
    finally:
        browser.close()


def summarize(trials: list[dict], arms: list[str]) -> str:
    phases = ["idle", "zscroll", "pan2d", "rotate3d", "zoom3d", "select"]
    keys = ["fps", "frame_p95", "frame_p99", "jank_frac", "tbt_ms_per_s", "slow_events",
            "ack_p50", "ack_p95"]
    lines = []
    for ph in phases:
        lines.append(f"\n== {ph}  (median over trials)")
        lines.append(f"{'arm':10s}" + "".join(f"{k:>14s}" for k in keys))
        for a in arms:
            rows = [t["phases"][ph] for t in trials if t["arm"] == a and ph in t["phases"]]
            if not rows:
                continue
            lines.append(f"{a:10s}" + "".join(
                f"{statistics.median(r[k] for r in rows):14.3f}" for k in keys))
    lines.append("\n== load / storage / errors")
    for a in arms:
        ts = [t for t in trials if t["arm"] == a]
        rd = [t["ready_s"] for t in ts if t["ready_s"] is not None]
        lines.append(
            f"{a:10s} ready_s med={statistics.median(rd) if rd else float('nan'):.1f} "
            f"(n_ready={len(rd)}/{len(ts)})  ls_bytes med="
            f"{statistics.median(t['storage']['bytes_utf16'] for t in ts):.0f}  "
            f"history_states med={statistics.median(t['storage']['history_states'] for t in ts):.0f}  "
            f"heap_mb med={statistics.median((t['storage']['heap_mb'] or 0) for t in ts):.0f}  "
            f"state_kb med={statistics.median(t['storage'].get('state_kb') or 0 for t in ts):.1f}  "
            f"errors={sum(t['n_errors'] for t in ts)} quota={sum(t['quota_errors'] for t in ts)}  "
            f"gl={sorted({t['renderer'] for t in ts})}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True, help="NAME=DIST[:record]")
    ap.add_argument("--trials", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--ready-timeout", type=float, default=60.0)
    ap.add_argument("--headless-mode", choices=["new", "shell"], default="new")
    ap.add_argument("--cpu-throttle", type=float, default=1.0,
                    help="Chrome CPU slowdown factor for the page (4 = Lighthouse mid-tier)")
    ap.add_argument("--visible-segments", type=int, default=0)
    ap.add_argument("--hidden-segments", type=int, default=0)
    ap.add_argument("--annotations", type=int, default=0)
    ap.add_argument("--roots-parquet", default=SEED_ROOTS)
    ap.add_argument("--out", default="bench_viewer_recording.json")
    args = ap.parse_args()
    args.scene = make_scene(args)
    print(f"scene: {len(args.scene['layers'][1]['segments'])} segments, "
          f"{args.annotations} annotations, {len(json.dumps(args.scene)) / 1000:.1f} kB; "
          f"cpu_throttle={args.cpu_throttle}", flush=True)

    arms = []
    for spec in args.arm:
        name, rest = spec.split("=", 1)
        dist, _, flag = rest.partition(":")
        arms.append({"name": name, "dist": dist, "record": flag == "record"})
        print(f"arm {name}: {viewer_provenance(Path(dist))} record={flag == 'record'}", flush=True)

    trials = []
    with sync_playwright() as pw:
        for t in range(args.trials):
            for k in range(len(arms)):
                arm = arms[(t + k) % len(arms)]
                print(f"trial {t} arm {arm['name']} ...", flush=True)
                try:
                    res = run_trial(pw, arm, args)
                except SystemExit:
                    raise
                except Exception as e:
                    print(f"  FAILED: {type(e).__name__}: {e}", flush=True)
                    continue
                res["trial"] = t
                trials.append(res)
                ph = res["phases"]
                print(f"  ready={res['ready_s']} gl={res['renderer']} "
                      f"rotate3d p95={ph.get('rotate3d', {}).get('frame_p95', float('nan')):.1f}ms "
                      f"ls={res['storage']['bytes_utf16']} errors={res['n_errors']}", flush=True)
                if t == 0:
                    print(f"  http={res['http']}\n  errors_head={res['errors_head'][:4]}", flush=True)
                Path(args.out).write_text(json.dumps(
                    {"arms": arms, "trials": trials,
                     "config": {k: v for k, v in vars(args).items() if k != "scene"}}, indent=1))
    print(summarize(trials, [a["name"] for a in arms]))


if __name__ == "__main__":
    main()
