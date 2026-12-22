"""Evaluate the error-search task on the EVAL-phase flip world.

Three subcommands (GPU node for `run`; the others are CPU):

  starts  frozen start states (JSON) for the eval world:
            main   spawns from the eval-phase targets with the TRAINING spawn
                   law (near-weighted + `--uniform-frac` uniform), so success
                   rates are comparable to training returns;
            probe  spawns near TRAIN-phase sites. In the eval world those are
                   drawn FIXED (v783), so a declare there is a memorised
                   location, not a seen error (memorisation probe).
  run     roll out a checkpoint (`--state-pkl`) or the random null policy on
          the frozen starts; per-step positions + actions are kept
          (ngllib_agent.evaluation.rollout).
  report  post-hoc metrics from one `run` output:
            success@b       first find within b steps (b = --budgets)
            precision       correct declares / all declares
            steps_to_find   median over found episodes
            per-site bias   success split by the anchor site's kind, moved-piece
                            size (level-2 nodes) and edit density (unit_ops)
            ghost rate      declares within eps of a TRAIN site point, main and
                            probe sets (memorisation).

    python scripts/eval_flip_search.py starts --config configs/native_flip_search.yaml \
        --gate-eval .../gate_eval.parquet --gate-train .../gate_train.parquet --n 400 --n-probe 100 \
        --out eval_flip_search_v1.json
    python scripts/eval_flip_search.py run --config ... --starts eval_flip_search_v1.json \
        (--state-pkl ckpt.pkl | --random) --output res.json
    python scripts/eval_flip_search.py report --config ... --result res.json [--gate-train ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np
import yaml

SIZE_BINS = [(1, 1, "1"), (2, 3, "2-3"), (4, 10, "4-10"), (11, 10**9, ">10")]


def load_cfg(path, sets):
    cfg = yaml.safe_load(open(path))
    for o in sets:
        k, _, v = o.partition("=")
        node = cfg
        for p in k.split(".")[:-1]:
            node = node.setdefault(p, {})
        node[k.split(".")[-1]] = yaml.safe_load(v)
    return cfg


def eval_overrides(cfg, gate_eval):
    """Point the config at the EVAL-phase world (table, meshes, targets)."""
    bank = os.path.dirname(cfg["search"]["sites"])
    cfg["search"]["phase"] = "eval"
    cfg["search"]["gate"] = gate_eval or os.path.join(bank, "final_eval.parquet")
    cfg["env"]["flip"]["table"] = os.path.join(bank, "eval_gated.npz")
    cfg["env"]["flip"]["mesh_dir"] = os.path.join(bank, "meshes_eval_gated")
    return cfg


def size_bin(n):
    return next(lbl for lo, hi, lbl in SIZE_BINS if lo <= n <= hi)


# --------------------------------------------------------------------------

def cmd_starts(args):
    from ngllib_agent.search import FlipSearchProvider, TargetIndex, load_targets
    cfg = eval_overrides(load_cfg(args.config, args.set), args.gate_eval)
    sc, sp = cfg["search"], cfg["search"].get("spawn", {})
    sites_e, pts_e, owner_e = load_targets(sc["sites"], sc["gate"], "eval")
    idx_e = TargetIndex(pts_e)
    skel = None
    if cfg["env"].get("parquet_path"):
        from ngllib_agent.providers import FlywireSkeletonProvider
        skel = FlywireSkeletonProvider(cfg["env"]["parquet_path"])
    kw = dict(near_scale_um=float(sp.get("near_scale_um", 10.0)), min_um=float(sp.get("min_um", 4.0)),
              max_um=float(sp.get("max_um", 60.0)), eps_um=float(cfg.get("reward", {}).get("eps_um", 1.0)),
              projection_scale_range=tuple(sp.get("projection_scale_range", (4000.0, 20000.0))),
              cross_section_scale=float(sp.get("cross_section_scale", 1.0)))
    rng = np.random.default_rng(args.seed)
    starts = []
    main = FlipSearchProvider(sites_e, idx_e, skel, uniform_frac_start=args.uniform_frac, **kw)
    for i in range(args.n):
        st, info = main(rng, None)
        starts.append({"id": f"main-{i:05d}", "state": st, "task_info": {**info, "set": "main"}})
    # POSITIVE CONTROL: starts placed AT an error (within the success radius), alternating
    # false merges and false splits; the view is drawn as for any other start.
    from ngllib_agent.search import VOXEL_NM
    false_merge = (sites_e["drawn_as"] != sites_e["atom_old"]).to_numpy()
    for i in range(args.at_site):
        j = int(rng.choice(np.flatnonzero(false_merge == (i % 2 == 0))))
        row, own = sites_e.iloc[j], pts_e[owner_e == j]
        q = own[np.linalg.norm(own - [row.cx, row.cy, row.cz], axis=1).argmin()]      # its most central edit point
        ang = rng.uniform(0, 2 * np.pi)
        p = q + args.at_site_offset_um * 1000.0 * np.array([np.cos(ang), np.sin(ang), 0.0])
        st, _ = main(rng, None)
        st["position"] = (p / VOXEL_NM).tolist()
        starts.append({"id": f"site-{i:05d}", "state": st, "task_info": {
            "spawn": "at_site", "set": "main", "anchor_site": int(row.site_id),
            "error_type": "false merge" if false_merge[j] else "false split",
            "nearest_target_um": idx_e.nearest(p)[0] / 1000}})
    if args.n_probe:
        sites_t, _, _ = load_targets(sc["sites"], args.gate_train, "train")
        # anchors at TRAIN sites; eps-rejection still against the EVAL targets
        probe = FlipSearchProvider(sites_t, idx_e, None, **kw)
        for i in range(args.n_probe):
            st, info = probe(rng, None)
            starts.append({"id": f"probe-{i:05d}", "state": st, "task_info": {**info, "set": "probe"}})
    with open(args.out, "w") as f:
        json.dump(starts, f)
    n_near = sum(s["task_info"]["spawn"] == "near" for s in starts if s["task_info"]["set"] == "main")
    print(f"[starts] {len(starts)} starts ({args.n} main: {n_near} near / {args.n - n_near} uniform; "
          f"{args.n_probe} probe) -> {args.out}", flush=True)


class RandomPolicy:
    def __init__(self, space):
        self.space = space

    def act(self, obs):
        return self.space.sample()


def cmd_run(args):
    from ngllib_agent.distributed.checkpoint import atomic_json
    from ngllib_agent.env_build import build_env
    from ngllib_agent.evaluation import StatePklPolicy, checkpoint_config, rollout
    import torch
    cfg = load_cfg(args.config, args.set)
    if args.state_pkl:
        cfg = checkpoint_config(args.state_pkl, cfg)
    cfg = eval_overrides(cfg, args.gate_eval)
    if args.vlm:
        # a VLM reads the rendered frame itself: raw obs, both panes, one fixed capture size
        cfg["obs"] = {**cfg.get("obs", {}), "mode": "raw"}
        cfg["action"]["verbs"] = args.vlm_verbs          # 7 = with the scroll verb
        cfg["env"].update(left_pane=True, right_pane=True, image_size=None, capture_scale=args.vlm_capture_scale)
    cfg["env"]["max_episode_steps"] = args.max_steps
    if args.terminate_on_declare:      # one-shot protocol: the first declare ends the episode
        cfg.setdefault("reward", {})["declare_terminates"] = True
    cfg["env"]["reset_ahead"] = False
    cfg["env"]["stagger_first_episode"] = False
    starts = json.load(open(args.starts))
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        starts = starts[k::n]
    if args.only:
        want = args.only.replace("+", ",").split(",")      # "+" survives sbatch --export, which splits on commas
        by_id = {str(s["id"]): s for s in starts}
        starts = [by_id[i] for i in want]          # KeyError names a start that is not in the set
    name = args.state_pkl or (f"vlm:{args.vlm}" if args.vlm else "random")
    res = dict(checkpoint=name, stochastic=args.stochastic, max_steps=args.max_steps,
               starts=os.path.abspath(args.starts), verbs=int(cfg["action"]["verbs"]),
               search=cfg["search"], reward=cfg.get("reward", {}), complete=False, episodes=[])
    usage_before = {}
    if args.vlm and os.path.exists(args.output):
        # every step was paid for: continue an interrupted run instead of redoing it
        old = json.load(open(args.output))
        if (old.get("checkpoint"), old.get("max_steps"), old.get("starts")) != (name, args.max_steps, res["starts"]):
            raise SystemExit(f"{args.output} holds a different run; choose another --output")
        res["episodes"] = old["episodes"]
        usage_before = {k: v for k, v in old.get("vlm", {}).items() if isinstance(v, int) and not isinstance(v, bool)}
        print(f"[run] resuming: {len(res['episodes'])} episodes already done", flush=True)
    done = {e["id"] for e in res["episodes"]}
    env = build_env(cfg)
    if args.vlm:
        from ngllib_agent.env_build import action_spec_from_config
        from ngllib_agent.vlm_policy import VLMPolicy
        policy = VLMPolicy(action_spec_from_config(cfg["action"]), open(args.vlm_prompt).read(),
                           model=args.vlm, effort=args.vlm_effort,
                           capture_scale=args.vlm_capture_scale, log_path=args.vlm_log,
                           frame_dir=args.vlm_frames, reasoning=args.vlm_reasoning)
    elif args.random:
        policy = RandomPolicy(env.action_space)
    else:
        policy = StatePklPolicy(args.state_pkl, env, cfg.get("model", {}), args.stochastic)
    for s in starts:
        if str(s["id"]) in done:
            continue
        seed = (args.seed + int(hashlib.sha256(s["id"].encode()).hexdigest()[:8], 16)) % (2**31)
        torch.manual_seed(seed)
        env.action_space.seed(seed)
        ep = rollout(env, policy, s, args.max_steps, seed)
        ep["task_info"] = s["task_info"]
        res["episodes"].append(ep)
        if args.vlm:
            st = policy.stats
            res["vlm"] = dict(model=args.vlm, effort=args.vlm_effort, prompt=os.path.abspath(args.vlm_prompt), capture_scale=args.vlm_capture_scale,
                              **{k: v + usage_before.get(k, 0) for k, v in st.items() if isinstance(v, int)})
            atomic_json(res, args.output)
            print(f"[run] {len(res['episodes'])}/{len(starts)} steps={ep['steps']} return={ep['episode_return']:+.2f} "
                  f"calls={res['vlm']['calls']} tokens in/out={res['vlm']['input_tokens']}/{res['vlm']['output_tokens']}",
                  flush=True)
        elif len(res["episodes"]) % 10 == 0:
            atomic_json(res, args.output)
            print(f"[run] {len(res['episodes'])}/{len(starts)}", flush=True)
    res["complete"] = True
    atomic_json(res, args.output)
    env.close()
    print("EVAL-RUN-DONE", flush=True)


def cmd_report(args):
    import pandas as pd
    from ngllib_agent.search import VOXEL_NM, TargetIndex, load_targets
    res = json.load(open(args.result))
    sc = res["search"]
    eps = float(res["reward"].get("eps_um", 1.0)) * 1000
    sites_e, pts_e, own_e = load_targets(sc["sites"], sc["gate"], "eval")
    idx_e = TargetIndex(pts_e)
    idx_t = None
    if args.gate_train:
        _, pts_t, _ = load_targets(sc["sites"], args.gate_train, "train")
        idx_t = TargetIndex(pts_t)
    dec = res["verbs"] - 1
    sid = {int(v): i for i, v in enumerate(sites_e["site_id"])}
    rows = []
    for ep in res["episodes"]:
        ti = ep["task_info"]
        declares = [(t, np.asarray(s["position"], float) * VOXEL_NM) for t, s in enumerate(ep["trace"])
                    if int(s["action"][0]) == dec]
        hits = [(t, idx_e.nearest(p)) for t, p in declares]
        good = [(t, d, i) for t, (d, i) in hits if d <= eps]
        ghost = sum(idx_t.nearest(p)[0] <= eps for _, p in declares) if idx_t else np.nan
        found = good[0] if good else None
        anchor = sites_e.iloc[sid[ti["anchor_site"]]] if ti.get("anchor_site") in sid else None
        rows.append(dict(id=ep["id"], set=ti.get("set", "main"), spawn=ti.get("spawn"),
                         start_um=ti.get("nearest_target_um"), steps=ep["steps"],
                         found_step=(found[0] + 1) if found else np.nan,
                         n_declares=len(declares), n_good=len(good), n_ghost=ghost,
                         found_kind=sites_e.iloc[own_e[found[2]]]["kind"] if found else None,
                         anchor_kind=anchor["kind"] if anchor is not None else None,
                         anchor_size=size_bin(len(json.loads(anchor["atom_l2"]))) if anchor is not None else None,
                         anchor_dense=bool(anchor["unit_ops"] >= 50) if anchor is not None else None))
    df = pd.DataFrame(rows)
    budgets = [int(b) for b in args.budgets.split(",")]
    out = {"checkpoint": res["checkpoint"], "episodes": len(df), "complete": res["complete"]}
    for name, g in df.groupby("set"):
        m = {"n": len(g)}
        for b in budgets:
            m[f"success@{b}"] = float((g["found_step"] <= b).mean())
        nd = int(g["n_declares"].sum())
        m["declares_per_ep"] = nd / len(g)
        m["precision"] = float(g["n_good"].sum() / nd) if nd else np.nan
        m["median_steps_to_find"] = float(g["found_step"].median()) if g["found_step"].notna().any() else np.nan
        if idx_t is not None:
            m["ghost_declare_frac"] = float(g["n_ghost"].sum() / nd) if nd else np.nan
        if name == "main":
            b = budgets[-1]
            for col in ("spawn", "anchor_kind", "anchor_size", "anchor_dense"):
                m[f"success@{b}_by_{col}"] = {str(k): [float((v['found_step'] <= b).mean()), len(v)]
                                              for k, v in g.groupby(col)}
            m["found_kind"] = g["found_kind"].value_counts().to_dict()
        out[name] = m
    print(json.dumps(out, indent=1, default=float), flush=True)
    if args.out:
        df.to_csv(args.out, index=False)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("starts", "run", "report"):
        p = sub.add_parser(name)
        p.add_argument("--config", default="configs/native_flip_search.yaml")
        p.add_argument("--set", action="append", default=[])
        p.add_argument("--gate-eval")
        p.add_argument("--gate-train")
    s = sub.choices["starts"]
    s.add_argument("--n", type=int, default=400)
    s.add_argument("--n-probe", type=int, default=100)
    s.add_argument("--uniform-frac", type=float, default=0.3)
    s.add_argument("--at-site", type=int, default=0, help="positive-control starts placed at an error's edit point")
    s.add_argument("--at-site-offset-um", type=float, default=0.3, help="in-plane offset of those starts from the edit point")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)
    r = sub.choices["run"]
    r.add_argument("--starts", required=True)
    r.add_argument("--state-pkl")
    r.add_argument("--random", action="store_true")
    r.add_argument("--vlm", metavar="MODEL", help="Claude model id as the policy (one API call per step; "
                   "needs ANTHROPIC_API_KEY), e.g. claude-opus-5-5")
    r.add_argument("--vlm-prompt", default="configs/prompts/search_eval.txt",
                   help="system prompt, sent verbatim (it lists the actions itself)")
    r.add_argument("--vlm-verbs", type=int, default=7, choices=[6, 7],
                   help="action space for the VLM: 7 = with scroll (mouse wheel), 6 = without")
    r.add_argument("--vlm-effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    r.add_argument("--vlm-capture-scale", type=float, default=0.5, help="frame size: 0.5 = 900x450, 1.0 = 1800x900")
    r.add_argument("--vlm-frames", help="directory for the frames sent to the model (PNG per step)")
    r.add_argument("--vlm-log", help="per-step jsonl (parsed action, raw reply, tokens)")
    r.add_argument("--stochastic", action="store_true")
    r.add_argument("--max-steps", type=int, default=600)
    r.add_argument("--terminate-on-declare", action="store_true",
                   help="any declare ends the episode, right or wrong (default: only a correct one does)")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--shard", help="k/n: run every n-th start from k")
    r.add_argument("--only", help="start ids to run, in this order, separated by + or ,")
    r.add_argument("--vlm-reasoning", action="store_true",
                   help="log a summary of the model's thinking per step (does not change the prompt)")
    r.add_argument("--output", required=True)
    q = sub.choices["report"]
    q.add_argument("--result", required=True)
    q.add_argument("--budgets", default="150,300,600")
    q.add_argument("--out", help="per-episode CSV")
    args = ap.parse_args()
    if args.cmd == "run" and sum(map(bool, (args.random, args.state_pkl, args.vlm))) != 1:
        ap.error("run needs exactly one of --state-pkl, --random, --vlm")
    {"starts": cmd_starts, "run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
