"""Replay of a VLM eval episode: the frames the model saw, with its action on each.

Reads the frames (`--vlm-frames` dir) and the per-step log (`--vlm-log` jsonl)
of scripts/eval_flip_search.py and writes one video per episode. Frame k is
what the model saw before its action k+1, so each frame is captioned with the
action it then chose; a click is marked where the model aimed (ring) and where
the click grid snapped it (cross). CPU only.

    python scripts/vlm_recording.py --frames <dir> --log <vlmlog.jsonl> --out <dir> [--fps 1.5]
"""

from __future__ import annotations

import argparse
import collections
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def snapped(x, y, cols=32, rows=16, x0=0.0, y0=11.5, x1=900.0, y1=438.0):
    """Centre of the click-grid cell a pixel falls in (900x450 frame, default grid)."""
    c = min(max(int((x - x0) / ((x1 - x0) / cols)), 0), cols - 1)
    r = min(max(int((y - y0) / ((y1 - y0) / rows)), 0), rows - 1)
    return x0 + (c + 0.5) * (x1 - x0) / cols, y0 + (r + 0.5) * (y1 - y0) / rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=1.5)
    ap.add_argument("--scale", type=int, default=2, help="integer upscale of the 900x450 frame")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    steps = collections.defaultdict(dict)
    for line in open(args.log):
        r = json.loads(line)
        steps[r["episode"]][r["step"]] = r
    font = ImageFont.load_default()
    try:
        font = ImageFont.load_default(size=14 * args.scale)
    except TypeError:        # older Pillow: fixed-size bitmap font
        pass
    import imageio.v2 as imageio

    for ep, by_step in sorted(steps.items()):
        n = max(by_step)
        bar = 30 * args.scale
        path = os.path.join(args.out, f"{ep}.mp4")
        with imageio.get_writer(path, fps=args.fps, codec="libx264", quality=8, macro_block_size=2) as w:
            for k in range(n + 1):
                f = os.path.join(args.frames, f"{ep}_{k:04d}.png")
                if not os.path.exists(f):
                    continue
                img = Image.open(f).convert("RGB")
                s = args.scale
                img = img.resize((img.width * s, img.height * s), Image.NEAREST)
                canvas = Image.new("RGB", (img.width, img.height + bar), (20, 20, 20))
                canvas.paste(img, (0, bar))
                d = ImageDraw.Draw(canvas)
                r = by_step.get(k + 1)
                if r is None:
                    text = f"{ep}   after step {k}: final frame"
                else:
                    name, a = r["action"]
                    text = f"{ep}   step {k + 1}/{n}:  {name} {' '.join(str(v) for v in a)}"
                    if r.get("problem"):
                        text += f"   [{r['problem']} -> no-op]"
                    if name in ("move_to", "select"):
                        x, y = a
                        sx, sy = snapped(x, y)
                        d.ellipse([x * s - 6 * s, y * s + bar - 6 * s, x * s + 6 * s, y * s + bar + 6 * s],
                                  outline=(255, 255, 255), width=2)
                        d.line([sx * s - 5 * s, sy * s + bar, sx * s + 5 * s, sy * s + bar], fill=(255, 255, 0), width=2)
                        d.line([sx * s, sy * s + bar - 5 * s, sx * s, sy * s + bar + 5 * s], fill=(255, 255, 0), width=2)
                d.text((8 * s, 6 * s), text, fill=(255, 255, 255), font=font)
                w.append_data(np.asarray(canvas))
        print(f"RECORDING {path} ({n} steps, {os.path.getsize(path) >> 10} KB)", flush=True)


if __name__ == "__main__":
    main()
