"""One figure per declare of a search eval: where it declared vs where the error is.

For every episode that ended with a declare (scripts/eval_flip_search.py result
files), one row per error worth looking at -- the CLOSEST scored error (by edit
point, which is what the reward uses) and, when a different error's altered
piece lies within 3 um of the declare, that error too. Each row has four panels:

  AT THE DECLARE   EM section at the declare point. Only the segments that matter
                   are coloured: the row's error (orange + cyan) and the segment
                   under the declare (green). White cross + ring = declare and the
                   success radius.
  AT THE ERROR     the same, on the section of the error's edit point nearest the
                   declare. Magenta diamond = the error location (edit point).
  3D OBLIQUE /     the meshes of those same segments around both places, with the
  3D TOP           declare (white) and the error location (magenta) marked.

Colours. A reinstated error draws one PIECE of neuron with the wrong label:
  orange  the piece that is drawn wrongly
  cyan    the other segment of the error: for a false MERGE the neuron the piece
          is wrongly drawn as part of; for a false SPLIT the neuron the piece
          was cut off from
  green   the segment under the declare (when it is not one of the two above)
CPU only.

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
RES = 16.0            # nm per pixel of the 2D panels (the segmentation's base resolution)
HALF_NM = 3000.0      # 2D panel half-width
P = 540               # panel size, px
ORANGE, CYAN, GREEN, MAGENTA, WHITE = (255, 140, 0), (0, 200, 255), (150, 255, 70), (255, 0, 255), (255, 255, 255)


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:      # older Pillow: fixed-size bitmap font
        return ImageFont.load_default()


def diamond(d, x, y, r, fill=MAGENTA):
    d.polygon([(x, y - r), (x + r, y), (x, y + r), (x - r, y)], fill=fill, outline=WHITE)


def cross(d, x, y, r=12, width=3):
    d.line([x - r, y, x + r, y], fill=WHITE, width=width)
    d.line([x, y - r, x, y + r], fill=WHITE, width=width)


class Site:
    """One bank error: the piece it draws wrongly and the segment it pairs with."""

    def __init__(self, row):
        self.id, self.kind = int(row.site_id), str(row.kind)
        self.atom_new, self.atom_old, self.drawn_as = int(row.atom_new), int(row.atom_old), int(row.drawn_as)
        self.pts = np.asarray(json.loads(row.points_nm), float).reshape(-1, 3)
        # the piece keeps its OLD label -> it is cut off from its neuron (a merge edit undone);
        # otherwise it takes another neuron's label -> it is wrongly joined to it (a split edit undone)
        self.false_merge = self.drawn_as != self.atom_old

    @property
    def what(self) -> str:
        if self.false_merge:
            return "FALSE MERGE: the orange neuron is drawn as part of the cyan one"
        return "FALSE SPLIT: the orange piece is drawn as its own segment, cut off from the cyan neuron"

    def masks(self, drawn, fixed):
        piece = (fixed == self.atom_new) & (drawn == self.drawn_as) & (drawn != fixed)
        other = ((drawn == self.drawn_as) & ~piece) if self.false_merge else (drawn == self.atom_new)
        return piece, other


class World:
    def __init__(self, bank):
        from ngllib.dataset import DatasetSpec
        from ngllib.simulator.em import EMTiles, MeshStore, Source

        self.bank = bank
        table = f"{bank}/eval_gated.npz"
        self.flip = EMTiles(Source(DatasetSpec(em_url=EM, seg_url=M783, voxel_nm=VOX, flip_seg_url=M630, flip_table=table)))
        self.plain = EMTiles(Source(DatasetSpec(em_url=EM, seg_url=M783, voxel_nm=VOX)))
        self.meshes = MeshStore(Source(DatasetSpec(em_url=EM, seg_url=M783, voxel_nm=VOX)))

    def section(self, centre_nm):
        """(EM gray, drawn ids, corrected ids), each [ny, nx], on centre's section at 16 nm."""
        cx, cy, cz = int(centre_nm[0] / RES), int(centre_nm[1] / RES), int(centre_nm[2] / 40.0)
        h = int(HALF_NM / RES)
        sl = np.s_[cx - h:cx + h, cy - h:cy + h, cz:cz + 1]
        drawn = np.asarray(self.flip._labels(0.0, sl)[0]).reshape(2 * h, 2 * h).T
        fixed = np.asarray(self.plain._labels(0.0, sl)[0]).reshape(2 * h, 2 * h).T
        em = np.asarray(self.flip._vol(2)[sl]).reshape(2 * h, 2 * h).T          # mip 2 = 16 nm
        return em, drawn, fixed

    def nearest_changed(self, p, half_nm=3000.0, half_z=25):
        """(distance nm, corrected id, drawn id) of the nearest voxel drawn differently
        from the corrected segmentation within the window around p, or None."""
        cx, cy, cz = int(p[0] / RES), int(p[1] / RES), int(p[2] / 40.0)
        h = int(half_nm / RES)
        sl = np.s_[cx - h:cx + h, cy - h:cy + h, cz - half_z:cz + half_z + 1]
        shape = (2 * h, 2 * h, 2 * half_z + 1)
        a = np.asarray(self.flip._labels(0.0, sl)[0]).reshape(shape)
        b = np.asarray(self.plain._labels(0.0, sl)[0]).reshape(shape)
        ix = np.argwhere(a != b)
        if not len(ix):
            return None
        nm = np.column_stack([(cx - h + ix[:, 0] + 0.5) * RES, (cy - h + ix[:, 1] + 0.5) * RES, (cz - half_z + ix[:, 2]) * 40.0])
        d = np.linalg.norm(nm - p, axis=1)
        j = int(d.argmin())
        k = tuple(ix[j])
        return float(d[j]), int(b[k]), int(a[k]), int((d <= 1000.0).sum())

    def mesh_points(self, label, drawn_world=True, cap=500_000):
        """Surface points (nm) of a segment: its prebuilt flip mesh when the drawn world
        redraws that label, else the released mesh. None when neither exists."""
        v = f = None
        path = f"{self.bank}/meshes_eval_gated/{label}.npz"
        if drawn_world and os.path.exists(path):
            with np.load(path) as z:
                v, f = np.asarray(z["vertices"], float), np.asarray(z["faces"])
        if v is None or not len(v):
            try:
                v, f = self.meshes.get(str(int(label)), lod=1)
                v = np.asarray(v, float)
            except Exception:      # noqa: BLE001 -- an id with no mesh: the panel just omits it
                return None
        pts = np.vstack([v, v[f].mean(1)]) if len(f) else v      # vertices + face centres
        if len(pts) > cap:
            pts = pts[np.random.default_rng(0).choice(len(pts), cap, replace=False)]
        return pts


def panel2d(world, centre_nm, site, declare_label, eps_nm, title, *, declare_nm=None, error_nm=None):
    em, drawn, fixed = world.section(centre_nm)
    rgb = np.repeat((em.astype(np.float32) * 0.8)[..., None], 3, axis=2)
    piece, other = site.masks(drawn, fixed)
    under = (drawn == declare_label) & ~piece & ~other if declare_label else np.zeros_like(piece)
    for mask, colour in ((under, GREEN), (other, CYAN), (piece, ORANGE)):
        rgb[mask] = 0.4 * rgb[mask] + 0.6 * np.asarray(colour, np.float32)
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((P, P), Image.NEAREST)
    d = ImageDraw.Draw(img)
    s = P / (2 * HALF_NM)

    def xy(v):
        return P / 2 + (v[0] - centre_nm[0]) * s, P / 2 + (v[1] - centre_nm[1]) * s

    for m in site.pts:                                      # the error's edit points on/near this section
        if abs(m[2] - centre_nm[2]) <= 200.0:
            x, y = xy(m)
            if 0 <= x < P and 0 <= y < P:
                diamond(d, x, y, 6)
    if error_nm is not None:
        x, y = xy(error_nm)
        r = eps_nm * s
        d.ellipse([x - r, y - r, x + r, y + r], outline=MAGENTA, width=2)
        diamond(d, x, y, 11)
    if declare_nm is not None:
        x, y = xy(declare_nm)
        r = eps_nm * s
        d.ellipse([x - r, y - r, x + r, y + r], outline=WHITE, width=2)
        cross(d, x, y)
    bar = 1000.0 * s
    d.line([14, P - 16, 14 + bar, P - 16], fill=WHITE, width=3)
    d.text((14, P - 38), "1 um", fill=WHITE, font=font(15))
    d.rectangle([0, 0, P, 24], fill=(0, 0, 0))
    d.text((6, 3), f"{title}   orange px {int(piece.sum())}, cyan px {int(other.sum())}", fill=WHITE, font=font(15))
    return img


def panel3d(sets, p, q, title, oblique):
    """Point-splat view of the meshes around the declare p and the error location q."""
    mid = (p + q) / 2
    half = max(np.linalg.norm(p - q) * 0.75, 12_000.0)
    az, el = (np.deg2rad(35.0), np.deg2rad(55.0)) if oblique else (0.0, 0.0)

    def project(v):
        w = np.asarray(v, float) - mid
        x = w[..., 0] * np.cos(az) - w[..., 1] * np.sin(az)
        y = w[..., 0] * np.sin(az) + w[..., 1] * np.cos(az)
        z = w[..., 2]
        return x, y * np.cos(el) - z * np.sin(el), y * np.sin(el) + z * np.cos(el)      # u, v, depth

    s = P / (2 * half)
    canvas = np.full((P, P, 3), 14, np.float32)
    us, vs, ds, cs = [], [], [], []
    for pts, colour in sets:
        if pts is None or not len(pts):
            continue
        keep = (np.abs(pts - mid) <= half * 1.6).all(1)
        u, v, depth = project(pts[keep])
        # the orange / green meshes lie ON the cyan one where they are the same surface:
        # pull them a little toward the viewer so they are not speckled away
        depth = depth - {ORANGE: 400.0, GREEN: 800.0}.get(colour, 0.0)
        us.append(u); vs.append(v); ds.append(depth); cs.append(np.tile(np.asarray(colour, np.float32), (len(u), 1)))
    if us:
        u, v, depth, col = np.concatenate(us), np.concatenate(vs), np.concatenate(ds), np.concatenate(cs)
        px, py = (P / 2 + u * s).astype(int), (P / 2 + v * s).astype(int)
        ok = (px >= 0) & (px < P - 1) & (py >= 0) & (py < P - 1)
        px, py, depth, col = px[ok], py[ok], depth[ok], col[ok]
        order = np.argsort(-depth)                          # far first, near painted last
        shade = 0.45 + 0.55 * (1.0 - (depth - depth.min()) / max(np.ptp(depth), 1.0))
        col = col * shade[:, None]
        for dx in (0, 1):
            for dy in (0, 1):
                canvas[py[order] + dy, px[order] + dx] = col[order]
    img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    pu, pv, _ = project(p)
    qu, qv, _ = project(q)
    a, b = (P / 2 + pu * s, P / 2 + pv * s), (P / 2 + qu * s, P / 2 + qv * s)
    d.line([a, b], fill=(190, 190, 190), width=1)
    diamond(d, b[0], b[1], 10)
    d.ellipse([a[0] - 9, a[1] - 9, a[0] + 9, a[1] + 9], outline=WHITE, width=2)
    cross(d, a[0], a[1], r=14, width=2)
    bar_um = 5 if half < 40_000 else 20
    d.line([14, P - 16, 14 + bar_um * 1000.0 * s, P - 16], fill=WHITE, width=3)
    d.text((14, P - 38), f"{bar_um} um", fill=WHITE, font=font(15))
    d.rectangle([0, 0, P, 24], fill=(0, 0, 0))
    d.text((6, 3), title, fill=WHITE, font=font(15))
    return img


def row(world, site, p, declare_label, eps_nm, heading):
    q = site.pts[np.linalg.norm(site.pts - p, axis=1).argmin()]        # the error location nearest the declare
    dist = float(np.linalg.norm(q - p))
    a = panel2d(world, p, site, declare_label, eps_nm, "AT THE DECLARE", declare_nm=p)
    b = panel2d(world, q, site, declare_label, eps_nm, "AT THE ERROR", error_nm=q)
    if site.false_merge:      # the joined object as drawn, with the wrongly joined neuron's own mesh over it
        sets = [(world.mesh_points(site.drawn_as), CYAN), (world.mesh_points(site.atom_new, drawn_world=False), ORANGE)]
    else:                     # the neuron without the piece, and the cut-off piece
        sets = [(world.mesh_points(site.atom_new), CYAN), (world.mesh_points(site.drawn_as), ORANGE)]
    missing = ""
    if declare_label and declare_label not in (site.drawn_as, site.atom_new):
        under = world.mesh_points(declare_label)
        sets.append((under, GREEN))
        if under is None or not len(under):
            missing = "   [no mesh found for the segment under the declare]"
    c = panel3d(sets, p, q, "3D OBLIQUE: white = declare, magenta = error location" + missing, oblique=True)
    e = panel3d(sets, p, q, "3D TOP (looking down the section axis)", oblique=False)
    delta = (q - p) / 1000.0
    text = [heading,
            f"site {site.id}   {site.what}",
            f"declare -> error location (nearest edit point): {dist / 1000:.2f} um   "
            f"(dx {delta[0]:+.1f}, dy {delta[1]:+.1f}, dz {delta[2]:+.1f} um = {delta[2] / 0.04:+.0f} sections)"]
    strip = Image.new("RGB", (4 * P + 50, P + 96), (0, 0, 0))
    d = ImageDraw.Draw(strip)
    for k, t in enumerate(text):
        d.text((12, 6 + k * 27), t, fill=(255, 225, 120) if k == 0 else WHITE, font=font(18))
    for k, im in enumerate((a, b, c, e)):
        strip.paste(im, (10 + k * (P + 10), 90))
    return strip, text


def legend(width):
    img = Image.new("RGB", (width, 34), (0, 0, 0))
    d = ImageDraw.Draw(img)
    x = 12
    for colour, label in ((ORANGE, "piece drawn wrongly"), (CYAN, "the error's other segment"), (GREEN, "segment under the declare")):
        d.rectangle([x, 8, x + 22, 26], fill=colour)
        d.text((x + 30, 7), label, fill=WHITE, font=font(17))
        x += 60 + 10 * len(label)
    diamond(d, x + 10, 17, 9)
    d.text((x + 28, 7), "error location (edit point)", fill=WHITE, font=font(17))
    x += 300
    cross(d, x + 10, 17, r=9, width=2)
    d.text((x + 28, 7), "declare (ring = success radius)", fill=WHITE, font=font(17))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--bank", default="/scratch/kp0374/search_bank_v630_exact/local_bank")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import pandas as pd
    from scipy.spatial import cKDTree

    from ngllib_agent.search import VOXEL_NM
    table = pd.read_parquet(f"{args.bank}/local_sites.parquet")
    passed = set(pd.read_parquet(f"{args.bank}/final_eval.parquet").query("passes")["site_id"])
    scored = table[table["in_eval"].astype(bool) & table["site_id"].isin(passed)].reset_index(drop=True)
    sites = [Site(r) for r in scored.itertuples()]
    by_rule = {(s.atom_new, s.drawn_as): s for s in sites}
    owner = np.concatenate([np.full(len(s.pts), i) for i, s in enumerate(sites)])
    tree = cKDTree(np.concatenate([s.pts for s in sites]))
    world = World(args.bank)
    summary = []
    for path in args.results:
        res = json.load(open(path))
        eps_nm = float(res["reward"].get("eps_um", 1.0)) * 1000.0
        for ep in res["episodes"]:
            last = ep["trace"][-1]
            if int(last["action"][0]) != 5:          # verb 5 = declare
                continue
            p = np.asarray(last["position"], float) * VOXEL_NM
            _, drawn, _ = world.section(p)
            declare_label = int(drawn[drawn.shape[0] // 2, drawn.shape[1] // 2])
            dist, idx = tree.query(p)
            closest = sites[int(owner[idx])]
            rows = [(closest, f"{ep['id']}  declared at step {ep['steps']}   --   CLOSEST SCORED ERROR (by edit point, what scoring uses)")]
            near = world.nearest_changed(p)
            note = "no altered voxel within 3 um of the declare"
            if near is not None:
                d_nm, fixed_id, drawn_id, n1 = near
                own = by_rule.get((fixed_id, drawn_id))
                note = f"nearest altered voxel {d_nm / 1000:.2f} um from the declare ({n1} altered voxels within 1 um)"
                if own is not None and own.id != closest.id:
                    rows.append((own, f"{ep['id']}   --   THE ERROR WHOSE ALTERED PIECE IS AT THE DECLARE ({note})"))
            strips, lines = [], []
            for site, heading in rows:
                strip, text = row(world, site, p, declare_label, eps_nm, heading)
                strips.append(strip); lines += text
            w = strips[0].width
            fig = Image.new("RGB", (w, 34 + sum(s.height for s in strips)), (0, 0, 0))
            fig.paste(legend(w), (0, 0))
            y = 34
            for sp in strips:
                fig.paste(sp, (0, y)); y += sp.height
            out = os.path.join(args.out, f"declare_{ep['id']}.png")
            fig.save(out)
            rec = dict(id=ep["id"], step=ep["steps"], rows=len(rows), note=note, closest_um=round(float(dist) / 1000, 2),
                       closest_site=closest.id, closest_type="false merge" if closest.false_merge else "false split",
                       other_site=rows[1][0].id if len(rows) > 1 else None,
                       other_type=("false merge" if rows[1][0].false_merge else "false split") if len(rows) > 1 else None,
                       other_um=round(float(np.linalg.norm(rows[1][0].pts - p, axis=1).min()) / 1000, 2) if len(rows) > 1 else None)
            summary.append(rec)
            print("FIGURE", out, flush=True)
            for t in lines:
                print("   ", t, flush=True)
            print("   ", note, flush=True)
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print("FIGURES_DONE", flush=True)


if __name__ == "__main__":
    main()
