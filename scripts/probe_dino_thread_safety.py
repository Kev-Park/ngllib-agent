"""Is the shared DINO encoder safe under ThreadedVectorEnv's concurrent encodes?

Each of N threads encodes ITS OWN fixed pair of pane images over and over, as
N environments of one runner do, and compares every result with the
single-threaded reference for those images. A mismatch means an environment
was handed features of another environment's frame. Run with the encoder's
lock removed (the code before the fix) and with it.

    python scripts/probe_dino_thread_safety.py --threads 4 --iters 400
"""

from __future__ import annotations

import argparse
import contextlib
import json
import threading
import time

import numpy as np

from ngllib_agent.obs.dino_encoder import DinoEncoder


def run(enc, images, refs, iters: int) -> dict:
    wrong = [0] * len(images)
    errors: list[str] = []
    start = threading.Barrier(len(images))

    def work(k):
        try:
            start.wait()
            for _ in range(iters):
                _, pt = enc.encode_tokens(images[k])
                if not np.allclose(pt.astype(np.float32), refs[k], atol=2e-2):
                    wrong[k] += 1
        except Exception as e:  # noqa: BLE001 - a crash is a result too
            errors.append(f"{type(e).__name__}: {e}"[:160])

    threads = [threading.Thread(target=work, args=(k,)) for k in range(len(images))]
    t0 = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    dt = time.monotonic() - t0
    n = iters * len(images)
    return {"encodes": n, "wrong": sum(wrong), "wrong_fraction": round(sum(wrong) / n, 4),
            "encodes_per_s": round(n / dt, 1), "errors": errors[:3]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--iters", type=int, default=400)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    # Two 450x450 panes per env, as the production observation; each env's differ.
    images = [[rng.integers(0, 255, (450, 450, 3), dtype=np.uint8) for _ in range(2)] for _ in range(args.threads)]
    out = {}
    for graph in (True, False):
        enc = DinoEncoder(use_cuda_graph=graph, patch_tokens=True)
        refs = [enc.encode_tokens(im)[1].astype(np.float32) for im in images]      # single-threaded
        spread = float(np.abs(refs[0] - refs[1]).mean())
        locked = run(enc, images, refs, args.iters)
        enc._lock = contextlib.nullcontext()                                      # the code before the fix
        unlocked = run(enc, images, refs, args.iters)
        out["cuda_graph" if graph else "eager"] = {"feature_distance_between_envs": round(spread, 3),
                                                   "with_lock": locked, "without_lock": unlocked}
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
