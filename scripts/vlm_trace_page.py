"""Step-by-step trace pages for VLM eval episodes: frame, action, reasoning.

Reads a result file, its per-step log (`--vlm-log`, with `--vlm-reasoning`
summaries when recorded) and the saved frames (`--vlm-frames`), and writes one
HTML page per episode plus an index. Each step shows the frame the model saw,
the action it then chose (white ring = where it aimed a click, yellow cross =
where the click grid put it), its reasoning, and how far the cursor was from
the nearest scored error location before and after the action. CPU only.

    PYTHONPATH=<ngllib>/src:src python scripts/vlm_trace_page.py --result r.json --log l.jsonl \
        --frames <dir> --out <dir> [--prefix 2026-12-17_trace-]
"""

from __future__ import annotations

import argparse
import html
import json
import os

import numpy as np
from PIL import Image, ImageDraw

CSS = """
body{font-family:Segoe UI,Arial,sans-serif;background:#111;color:#e6e6e6;margin:24px;line-height:1.45}
h1{font-size:21px} a{color:#7fb8ff} .note{color:#c8c8c8;font-size:14px;max-width:1100px}
.step{display:flex;gap:16px;border-top:1px solid #333;padding:14px 0;align-items:flex-start}
.step img{width:720px;border:1px solid #333;flex:none}
.act{font-family:Consolas,monospace;font-size:16px;color:#ffd54a}
.meta{color:#9ad;font-size:13px;margin:4px 0 8px}
.why{font-size:14px;white-space:pre-wrap;max-width:640px}
.declare{background:#2a1530;padding:6px}
table{border-collapse:collapse;margin:10px 0} td,th{border:1px solid #333;padding:5px 9px;font-size:14px;text-align:left}
"""


def snapped(x, y, cols=32, rows=16, x0=0.0, y0=11.5, x1=900.0, y1=438.0):
    c = min(max(int((x - x0) / ((x1 - x0) / cols)), 0), cols - 1)
    r = min(max(int((y - y0) / ((y1 - y0) / rows)), 0), rows - 1)
    return x0 + (c + 0.5) * (x1 - x0) / cols, y0 + (r + 0.5) * (y1 - y0) / rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="trace-")
    ap.add_argument("--bank", default="/scratch/kp0374/search_bank_v630_exact/local_bank")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    from ngllib_agent.search import VOXEL_NM, TargetIndex, load_targets
    _, pts, _ = load_targets(f"{args.bank}/local_sites.parquet", f"{args.bank}/final_eval.parquet", "eval")
    index = TargetIndex(pts)
    res = json.load(open(args.result))
    steps = {}
    for line in open(args.log):
        r = json.loads(line)
        steps[(r["episode"], r["step"])] = r          # a relaunch appends: the last record wins
    rows = []
    for ep in res["episodes"]:
        eid = ep["id"]
        pos = [np.asarray(ep["initial_position"], float) * VOXEL_NM] + [np.asarray(s["position"], float) * VOXEL_NM for s in ep["trace"]]
        dist = [index.nearest(p)[0] / 1000 for p in pos]
        from_start = [float(np.linalg.norm(p - pos[0])) / 1000 for p in pos]
        declared = int(ep["trace"][-1]["action"][0]) == 5
        ok = declared and dist[-1] <= float(res["reward"].get("eps_um", 1.0))
        body = [f"<!doctype html><html><head><meta charset='utf-8'><title>{eid}</title><style>{CSS}</style></head><body>",
                f"<h1>{eid} &mdash; {res['checkpoint']}</h1>",
                f"<p class='note'>{ep['steps']} steps, ended by {'a declare' if declared else 'the step limit'}"
                f"{' &mdash; <b>SUCCESS</b>' if ok else ''}. Started {dist[0]:.1f} um from the nearest scored error location; "
                f"closest approach {min(dist):.1f} um (after step {int(np.argmin(dist))}); final {dist[-1]:.1f} um. "
                "Each row: the frame the model saw, then the action it chose. White ring = where it aimed a click, "
                "yellow cross = where the click grid put it. Distances are to the nearest scored error location (edit point).</p>",
                f"<p class='note'><a href='{args.prefix}index.html'>&larr; all episodes</a></p>"]
        for k in range(1, len(ep["trace"]) + 1):
            r = steps.get((eid, k))
            src = os.path.join(args.frames, f"{eid}_{k - 1:04d}.png")
            name, a = (r["action"] if r else ("?", []))
            img_name = f"{args.prefix}{eid}_{k:03d}.jpg"
            if os.path.exists(src):
                im = Image.open(src).convert("RGB")
                if name in ("move_to", "select") and len(a) == 2:
                    d = ImageDraw.Draw(im)
                    x, y = a
                    sx, sy = snapped(x, y)
                    d.ellipse([x - 7, y - 7, x + 7, y + 7], outline=(255, 255, 255), width=2)
                    d.line([sx - 6, sy, sx + 6, sy], fill=(255, 255, 0), width=2)
                    d.line([sx, sy - 6, sx, sy + 6], fill=(255, 255, 0), width=2)
                im.save(os.path.join(args.out, img_name), quality=82)
            why = html.escape((r or {}).get("reasoning") or "(no reasoning recorded)")
            problem = f" &nbsp; [{r['problem']} &rarr; no-op]" if r and r.get("problem") else ""
            cls = "step declare" if name == "declare" else "step"
            body.append(
                f"<div class='{cls}' id='s{k}'><a href='{img_name}'><img src='{img_name}' loading='lazy'></a><div>"
                f"<div class='act'>step {k}: {name} {' '.join(str(v) for v in a)}{problem}</div>"
                f"<div class='meta'>nearest error location: {dist[k - 1]:.1f} um &rarr; {dist[k]:.1f} um &nbsp;|&nbsp; "
                f"from start: {from_start[k]:.1f} um</div><div class='why'>{why}</div></div></div>")
        body.append("</body></html>")
        page = f"{args.prefix}{eid}.html"
        open(os.path.join(args.out, page), "w", encoding="utf-8").write("\n".join(body))
        rows.append((eid, page, ep["steps"], "declare" if declared else "step limit", dist[0], min(dist), dist[-1], from_start[-1], ok))
        print("TRACE", page, flush=True)
    idx = [f"<!doctype html><html><head><meta charset='utf-8'><title>VLM traces</title><style>{CSS}</style></head><body>",
           f"<h1>VLM traces &mdash; {res['checkpoint']}</h1>",
           "<table><tr><th>Episode</th><th>Steps</th><th>Ended by</th><th>Start &rarr; error</th><th>Closest</th><th>Final</th>"
           "<th>Final &rarr; start</th><th>Result</th></tr>"]
    for eid, page, n, end, d0, dmin, d1, fs, ok in rows:
        idx.append(f"<tr><td><a href='{page}'>{eid}</a></td><td>{n}</td><td>{end}</td><td>{d0:.1f} um</td><td>{dmin:.1f} um</td>"
                   f"<td>{d1:.1f} um</td><td>{fs:.1f} um</td><td>{'SUCCESS' if ok else 'no'}</td></tr>")
    idx.append("</table></body></html>")
    open(os.path.join(args.out, f"{args.prefix}index.html"), "w", encoding="utf-8").write("\n".join(idx))
    print("TRACES_DONE", flush=True)


if __name__ == "__main__":
    main()
