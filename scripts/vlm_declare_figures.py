"""One figure per declare of a search eval: was the declare wrong, or the radius?

For every episode that ended with a declare (scripts/eval_flip_search.py
result files), three panels at the same scale plus a map:

  AT THE DECLARE   the EM section at the declare point with the segmentation
                   the agent was shown; cross = declare point, circle = the
                   success radius. Voxels drawn differently from the corrected
                   segmentation (an error on screen) are outlined in white.
  NEAREST ERROR    the same view centred on the nearest scored error's nearest
                   edit point, on that point's section: its changed voxels in
                   white, its edit points as yellow dots, and the radius.
  MAP              top-down map holding both: declare (cross + radius), every
                   scored edit point in range (red), the nearest site (yellow).

Printed per declare: the 3D distance to the nearest edit point (what the
reward uses) AND to the nearest changed voxel of the three nearest sites
(the error's visible extent) -- the second shows whether a declare on the
visible error would have been rejected by the edit-point radius. CPU only.

    PYTHONPATH=<ngllib>/src:src python scripts/vlm_declare_figures.py --results a.json b.json --out <dir>
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

EM = "precomputed://https://bossdb-open-data.s3.amazonaws.com/flywire/fafbv14"
M783, M630 = "precomputed://gs://flywire_v141_m783", "precomputed://gs://flywire_v141_m630"
VOX = (4.0, 4.0, 40.0)
RES = 16.0            # nm per pixel of the close-up panels (the segmentation's base resolution)
HALF_NM = 3000.0      # close-up half-width
PANEL = 640


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:      # older Pillow: fixed-size bitmap font
        return ImageFont.load_default()


def colourize(em_gray, ids):
    """EM with every segment tinted its Neuroglancer colour (as the 2D pane does)."""
    from ngllib.simulator.colors import segment_colors

    uniq, inv = np.unique(ids, return_inverse=True)
    lut = (segment_colors(uniq) * 255.0).astype(np.float32)
    lut[uniq == 0] = 0
    col = lut[inv.reshape(-1)].reshape(ids.shape + (3,))
    g = np.repeat(em_gray.astype(np.float32)[..., None], 3, axis=2)
    out = np.where((ids != 0)[..., None], 0.5 * col + 0.5 * g, g)
    return np.clip(out, 0, 255).astype(np.uint8)


class World:
    def __init__(self, table):
        from ngllib.dataset import DatasetSpec
        from ngllib.simulator.em import EMTiles, Source

        self.flip = EMTiles(Source(DatasetSpec(em_url=EM, seg_url=M783, voxel_nm=VOX, flip_seg_url=M630, flip_table=table)))
        self.plain = EMTiles(Source(DatasetSpec(em_url=EM, seg_url=M783, voxel_nm=VOX)))

    def section(self, centre_nm, half_nm=HALF_NM):
        """(EM gray, drawn ids, corrected ids), each [ny, nx], on centre's section at 16 nm."""
        cx, cy, cz = int(centre_nm[0] / RES), int(centre_nm[1] / RES), int(centre_nm[2] / 40.0)
        h = int(half_nm / RES)
        sl = np.s_[cx - h:cx + h, cy - h:cy + h, cz:cz + 1]
        drawn = np.asarray(self.flip._labels(0.0, sl)[0]).reshape(2 * h, 2 * h).T
        fixed = np.asarray(self.plain._labels(0.0, sl)[0]).reshape(2 * h, 2 * h).T
        em = np.asarray(self.flip._vol(2)[sl]).reshape(2 * h, 2 * h).T          # mip 2 = 16 nm
        return em, drawn, fixed

    def changed_voxels_nm(self, pts_nm, pad_xy_nm=3000.0, pad_z=12):
        """nm coordinates of voxels drawn differently from the corrected segmentation around a site."""
        lo = (pts_nm.min(0) - [pad_xy_nm, pad_xy_nm, 0]) / [RES, RES, 40.0]
        hi = (pts_nm.max(0) + [pad_xy_nm, pad_xy_nm, 0]) / [RES, RES, 40.0]
        x0, y0, z0 = int(lo[0]), int(lo[1]), int(lo[2]) - pad_z
        x1, y1, z1 = int(hi[0]) + 1, int(hi[1]) + 1, int(hi[2]) + pad_z + 1
        if (x1 - x0) * (y1 - y0) * (z1 - z0) > 60_000_000:      # a spread-out site: keep the read bounded
            return np.zeros((0, 3))
        sl = np.s_[x0:x1, y0:y1, z0:z1]
        shape = (x1 - x0, y1 - y0, z1 - z0)
        a = np.asarray(self.flip._labels(0.0, sl)[0]).reshape(shape)
        b = np.asarray(self.plain._labels(0.0, sl)[0]).reshape(shape)
        ix = np.argwhere(a != b)
        return np.column_stack([(x0 + ix[:, 0] + 0.5) * RES, (y0 + ix[:, 1] + 0.5) * RES, (z0 + ix[:, 2]) * 40.0])


def closeup(world, centre_nm, eps_nm, title, marks_nm=(), cross=True):
    em, drawn, fixed = world.section(centre_nm)
    rgb = colourize(em, drawn).astype(np.float32)
    diff = drawn != fixed
    rgb[diff] = 0.35 * rgb[diff] + 0.65 * 255.0
    img = Image.fromarray(rgb.astype(np.uint8)).resize((PANEL, PANEL), Image.NEAREST)
    d = ImageDraw.Draw(img)
    s = PANEL / (2 * HALF_NM)                       # px per nm
    c = PANEL / 2
    r = eps_nm * s
    d.ellipse([c - r, c - r, c + r, c + r], outline=(255, 255, 255), width=2)
    if cross:
        d.line([c - 14, c, c + 14, c], fill=(255, 255, 255), width=2)
        d.line([c, c - 14, c, c + 14], fill=(255, 255, 255), width=2)
    for m in marks_nm:                              # edit points near this section
        if abs(m[2] - centre_nm[2]) <= 200.0:
            x, y = c + (m[0] - centre_nm[0]) * s, c + (m[1] - centre_nm[1]) * s
            d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(255, 235, 0), outline=(0, 0, 0))
    d.rectangle([0, 0, PANEL, 26], fill=(0, 0, 0))
    d.text((6, 4), f"{title}   changed px on this section: {int(diff.sum())}", fill=(255, 255, 255), font=font(16))
    return img, int(diff.sum())


def overview(p, q, site_pts, all_pts, eps_nm):
    """Top-down (XY) map of the declare point p, the nearest edit point q and every scored point around."""
    mid = (p[:2] + q[:2]) / 2
    half = max(np.abs(p[:2] - q[:2]).max() / 2 + 3000.0, 5000.0)
    img = Image.new("RGB", (PANEL, PANEL), (18, 18, 18))
    d = ImageDraw.Draw(img)
    s = PANEL / (2 * half)

    def xy(v):
        return PANEL / 2 + (v[0] - mid[0]) * s, PANEL / 2 + (v[1] - mid[1]) * s

    near = all_pts[(np.abs(all_pts[:, :2] - mid) <= half).all(1)]
    for v in near:
        x, y = xy(v)
        d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(200, 60, 60))
    for v in site_pts:
        x, y = xy(v)
        d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(255, 235, 0))
    px, py = xy(p)
    qx, qy = xy(q)
    d.line([px, py, qx, qy], fill=(150, 150, 150), width=1)
    r = eps_nm * s
    d.ellipse([px - r, py - r, px + r, py + r], outline=(255, 255, 255), width=2)
    d.line([px - 10, py, px + 10, py], fill=(255, 255, 255), width=2)
    d.line([px, py - 10, px, py + 10], fill=(255, 255, 255), width=2)
    bar = 5000.0 * s                                # 5 um scale bar
    d.line([20, PANEL - 20, 20 + bar, PANEL - 20], fill=(255, 255, 255), width=3)
    d.text((20, PANEL - 44), "5 um", fill=(255, 255, 255), font=font(16))
    d.rectangle([0, 0, PANEL, 26], fill=(0, 0, 0))
    d.text((6, 4), "MAP (top-down): cross+circle = declare, yellow = nearest error, red = other errors",
           fill=(255, 255, 255), font=font(14))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--bank", default="/scratch/kp0374/search_bank_v630_exact/local_bank")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    from scipy.spatial import cKDTree

    from ngllib_agent.search import VOXEL_NM, load_targets
    sites, pts, owner = load_targets(f"{args.bank}/local_sites.parquet", f"{args.bank}/final_eval.parquet", "eval")
    tree = cKDTree(pts)
    world = World(f"{args.bank}/eval_gated.npz")
    for path in args.results:
        res = json.load(open(path))
        eps_nm = float(res["reward"].get("eps_um", 1.0)) * 1000.0
        for ep in res["episodes"]:
            last = ep["trace"][-1]
            if int(last["action"][0]) != 5:          # verb 5 = declare
                continue
            p = np.asarray(last["position"], float) * VOXEL_NM
            dist, idx = tree.query(p, k=min(400, len(pts)))
            q = pts[idx[0]]
            order = list(dict.fromkeys(int(owner[i]) for i in idx))[:3]       # the three nearest sites
            site = sites.iloc[order[0]]
            site_pts = pts[owner == order[0]]
            changed = [world.changed_voxels_nm(pts[owner == o]) for o in order]
            vis = [float(np.linalg.norm(c - p, axis=1).min()) if len(c) else float("nan") for c in changed]
            a, n_here = closeup(world, p, eps_nm, "AT THE DECLARE")
            b, _ = closeup(world, q, eps_nm, "NEAREST ERROR (its section)", marks_nm=site_pts, cross=False)
            c = overview(p, q, site_pts, pts, eps_nm)
            delta = (q - p) / 1000.0
            lines = [
                f"{ep['id']}   declared at step {ep['steps']}   position (voxels) {[round(v) for v in last['position']]}",
                f"nearest scored error: site {int(site.site_id)} ({site.kind})   3D distance to its nearest edit point "
                f"{dist[0] / 1000:.2f} um   (dx {delta[0]:+.1f}, dy {delta[1]:+.1f}, dz {delta[2]:+.1f} um = {delta[2] / 0.04:+.0f} sections)",
                "distance from the declare to the nearest CHANGED VOXEL of the three nearest errors: "
                + ", ".join("n/a" if np.isnan(v) else f"{v / 1000:.2f} um" for v in vis)
                + f"   |   success radius {eps_nm / 1000:g} um   |   changed px at the declare: {n_here}",
            ]
            fig = Image.new("RGB", (3 * PANEL + 40, PANEL + 110), (0, 0, 0))
            for k, im in enumerate((a, b, c)):
                fig.paste(im, (10 + k * (PANEL + 10), 100))
            d = ImageDraw.Draw(fig)
            for k, t in enumerate(lines):
                d.text((12, 8 + k * 28), t, fill=(255, 255, 255), font=font(18))
            out = os.path.join(args.out, f"declare_{ep['id']}.png")
            fig.save(out)
            print("FIGURE", out, flush=True)
            for t in lines:
                print("   ", t, flush=True)
    print("FIGURES_DONE", flush=True)


if __name__ == "__main__":
    main()
