"""PPO training entry point (agent_plan.md §12 `train.py` rewrite).

Config-driven RLlib PPO on the wrapped ngllib env with wandb logging and async
atomic checkpointing (§14c). Runs standalone (local Ray) or against an existing
cluster via RAY_ADDRESS (the coordinator's coord_learner.sh path).

    uv run python -m ngllib_agent.train \
        --run-name dist-rl-v1 --iters 250 \
        --train-batch-size 3072 --rollout-fragment-length 128 \
        --checkpoint-dir /scratch/kp0374/checkpoints/dist-rl-v1

Env-runner topology defaults to the PINNED 2-process x 16-thread/GPU config
(see the --num-env-runners note below); for N renderer nodes pass
`--num-env-runners <2*N>`.

Matching checkpoint directories resume automatically; `--resume` also permits
legacy checkpoints or an intentional configuration change.
"""

from __future__ import annotations

import argparse
import numbers
import os
from pathlib import Path
import time

# Ray auto-ships the CWD as a runtime_env under `uv run` (1.2GB repo) — see
# ppo_smoke.py. Must be set before ray is imported.
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
# Fresh local cluster unless the coordinator/caller supplies a real address —
# stale /tmp/ray/ray_current_cluster markers on previously-used nodes make a
# plain ray.init() join a dead head and hang (see ppo_smoke.py, 2026-07-07).
os.environ.setdefault("RAY_ADDRESS", "local")


def _restore_entropy_schedule(algo, lifetime_steps):
    """Initialize lazy learner schedulers before the first resumed PPO loss."""
    learner = algo.learner_group._learner
    restored = {}
    # RLlib creates these schedulers lazily and advances them AFTER an update.
    # They are not in the learner checkpoint. Iterating the module IDs also
    # initializes schedulers absent from the fresh LambdaDefaultDict.
    for module_id in learner.module.keys():
        scheduler = learner.entropy_coeff_schedulers_per_module[module_id]
        scheduler.update(timestep=lifetime_steps)
        restored[module_id] = float(scheduler.get_current_value())
    return restored


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ngllib_agent.train")
    ap.add_argument("--config", default=str(Path(__file__).with_name("configs") / "single_neuron.yaml"))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="Dotted config override applied after load, e.g. "
                         "obs.dino.cuda_graph=true or ppo.lr=1e-4. Value is parsed "
                         "as YAML (true/1.5/text). Repeatable. For throughput "
                         "sweeps without a config-file-per-lever.")
    ap.add_argument("--run-name", default=f"znav-{int(time.time())}")
    ap.add_argument("--iters", type=int, default=250)
    ap.add_argument("--obs", choices=["pos", "dino"], default=None)
    # Scale / placement.
    # PINNED default topology (2026-07-11, REFINEMENT.md R4-frontier): per GPU
    # node run 2 EnvRunner PROCESSES x 16 threaded envs each on a shared GPU.
    # Rationale: multi-process beats single-process threading ~+44% (escapes the
    # GIL on JPEG-decode + DINO-prep), and the per-node full-step ceiling (~35-40
    # sps) is host-side, NOT capture (raw capture does ~170/GPU) — so 2 procs
    # saturates the node and more GPUs/procs don't help. Multi-node: scale
    # --num-env-runners = 2 x (renderer nodes), keep the rest.
    ap.add_argument("--learner-gpu", action="store_true",
                    help="Run the (driver-local) learner's update on the GPU "
                         "instead of CPU — halves the synchronous PPO cycle "
                         "when sampling is fast (native renderer).")
    ap.add_argument("--runner-loss-slack", type=int, default=0,
                    help="Env runners that may drop out of a sampling round without RLlib "
                         "sampling a SECOND round. A round returns fragment x envs per live "
                         "runner; one runner short of --train-batch-size and RLlib samples "
                         "everyone again, so the learner gets ~2x the batch (job 1117579: one "
                         "runner died at startup -> 23 GB on the learner's 24 GB card -> OOM). "
                         "With slack K the per-runner fragment stays sized for the full batch "
                         "and RLlib's threshold drops to (N-K)/N of it: a normal round is "
                         "unchanged, and K lost runners still close it. Keep K/N under 10% "
                         "(RLlib rejects a larger fragment/batch mismatch).")
    ap.add_argument("--learner-gpu-idx", type=int, default=0,
                    help="Which visible GPU the driver-local learner uses (with --learner-gpu). "
                         "Ray does not reserve a GPU for it: at index 0 it shares the first "
                         "runners' card, and a 16k patch-token batch (an 11 GB allocation) "
                         "OOM'd there (job 1113233). Pack the runners on the first GPUs and "
                         "point this at a free one.")
    ap.add_argument("--object-store-gb", type=float, default=None,
                    help="Ray object store size for this training's ray.init(). "
                         "Ray's default reserves 30%% of NODE RAM (~113G on a "
                         "376G node) PER instance; several trainings on one node "
                         "(mgpu / sweeps) can OOM on that alone. Sample batches "
                         "here are ~100MB, so a few GB is plenty. None = Ray default.")
    ap.add_argument("--num-env-runners", type=int, default=2)
    ap.add_argument("--num-cpus-per-env-runner", type=float, default=1.0,
                    help="Ray CPU reservation per runner; with few GPUs per "
                         "runner this is what forces runners to SPREAD "
                         "across nodes instead of packing onto the head.")
    ap.add_argument("--num-envs-per-env-runner", type=int, default=16)
    ap.add_argument("--num-gpus-per-env-runner", type=float, default=0.5)
    ap.add_argument("--vector", choices=["spawn", "threads"], default="threads",
                    help="M>1 topology: process-per-env vs ThreadedVectorEnv (R4). "
                         "PINNED: threads (see --num-env-runners note).")
    # Sampling
    ap.add_argument("--lr", type=float, default=None,
                    help="Override ppo.lr. Scale WITH train-batch-size: native-v9-frag tripled the batch at fixed lr and underfit (sim 94.5 vs 99.5), which invalidated its fragment-length test.")
    ap.add_argument("--train-batch-size", type=int, default=None,
                    help="Defaults to config ppo.train_batch_size.")
    ap.add_argument("--rollout-fragment-length", default="auto")
    ap.add_argument("--sample-timeout-s", type=float, default=600.0)
    ap.add_argument("--recovery-mode", choices=["escalate", "in_place"], default=None,
                    help="ngllib glitch-recovery strategy A/B. None = config/ngllib "
                         "default (escalate).")
    # DEFAULT ON since the 2026-08-16 mitigation sweep: stagger alone won —
    # mean 101.1±2.1 sps vs base 96.5±2.7, worst-seed 98.2 vs 92.9, stragglers
    # 8.5%->3.1%, reset waves 63-85 -> 8-13 resets/10s. Zero steady-state cost.
    ap.add_argument("--stagger-first-episode", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="M1a: evenly-spaced shorter FIRST episodes desynchronize "
                         "TimeLimit truncations across each node's envs (kills the "
                         "synchronized reset waves). One-time cost, no steady tax.")
    ap.add_argument("--reset-ahead", action="store_true",
                    help="M5: pre-navigate the next episode in a warm browser "
                         "context while the current one steps; reset swaps pages "
                         "instead of paying navigate+settle on the critical path.")
    ap.add_argument("--no-spawn-curriculum", action="store_true",
                    help="Drop env.spawn_curriculum so every reset spawns at the "
                         "full distance distribution from step 0. For SPS "
                         "benchmarking: the curriculum's early near-target "
                         "episodes reset ~2x more often and understate the "
                         "sustained (post-anneal) training throughput.")
    # R10: coord-test-v7 showed RLlib will run indefinitely at ~15% throughput
    # while an EnvRunner restart churns (100 min at ~360s/iter vs 40s cruise).
    # On sustained degradation: force a checkpoint and exit 43 so the
    # coordinator respawns the workload from it (~5 min, the proven cure).
    # Non-coordinator launchers without a relaunch loop should pass
    # --no-degraded-exit or accept the early end (the run was wasting
    # walltime anyway; --resume continues it).
    ap.add_argument("--pane-mode",
                    choices=["atomic", "progressive", "concurrent", "random", "fresh", "meshblock"],
                    default=None,
                    help="Simulator 2D-pane fill policy (env.pane_mode); atomic is the "
                         "standard, progressive measured -11pp. Chrome ignores it.")
    ap.add_argument("--degraded-exit", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="Exit 43 (checkpoint first) when the median of the "
                         "last 5 iteration times exceeds 3x the run median "
                         "(floor 180s). Capped at 3 exits/2h via meta.json — "
                         "degradation that survives full restarts is "
                         "environmental and restarting only burns progress.")
    # Checkpoint / resume
    ap.add_argument("--checkpoint-dir", default=None,
                    help="Defaults to checkpoints/<run-name> under CWD.")
    ap.add_argument("--checkpoint-every", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-data-change", action="store_true",
                    help="Explicitly permit a resumed checkpoint to use different task data")
    # Logging
    ap.add_argument("--wandb-mode", choices=["online", "offline", "disabled"],
                    default="disabled")
    ap.add_argument("--wandb-project", default="ngllib-agent")
    return ap


def _scalars(d: dict, prefix: str) -> dict:
    """Flatten numeric leaves one level deep for wandb."""
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, numbers.Number):
            out[f"{prefix}/{k}"] = float(v)
    return out


def main(argv=None) -> int:
    args = build_argparser().parse_args(argv)

    import ray
    from ray.rllib.algorithms.ppo import PPOConfig
    from ray.tune.registry import register_env

    import wandb

    from .degradation import DegradationDetector
    from .distributed.checkpoint import (
        AsyncCheckpointer,
        atomic_json,
        atomic_pickle,
        load_checkpoint,
        public_config,
        resume_metadata,
    )
    from .env_build import load_config, make_env_creator

    cfg = load_config(args.config)
    # --set dotted overrides (applied before any cfg-derived setup below).
    if args.set:
        import yaml as _yaml
        for override in args.set:
            key, sep, val = override.partition("=")
            if not sep:
                raise SystemExit(f"--set expects KEY=VALUE, got {override!r}")
            node = cfg
            parts = key.strip().split(".")
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = _yaml.safe_load(val)
    if args.obs is not None:
        cfg.setdefault("obs", {})["mode"] = args.obs
    args.obs = cfg.get("obs", {}).get("mode", "dino")
    if args.obs == "dino" and not cfg.get("obs", {}).get("dino", {}).get("patch_tokens", False):
        raise ValueError("New DINO training requires obs.dino.patch_tokens=true; pooled CLS training is not supported")
    if args.recovery_mode:
        cfg.setdefault("env", {})["recovery_mode"] = args.recovery_mode
    if args.stagger_first_episode:
        cfg.setdefault("env", {})["stagger_first_episode"] = True
    if args.reset_ahead:
        cfg.setdefault("env", {})["reset_ahead"] = True
    if args.pane_mode:
        cfg.setdefault("env", {})["pane_mode"] = args.pane_mode
    if args.no_spawn_curriculum:
        cfg.setdefault("env", {}).pop("spawn_curriculum", None)
    pc = cfg.get("ppo", {})
    train_batch = args.train_batch_size or pc.get("train_batch_size", 2000)
    fragment = args.rollout_fragment_length
    if fragment == 'auto':
        fragment = pc.get('rollout_fragment_length', fragment)
    if args.runner_loss_slack:
        n, per = args.num_env_runners, args.num_envs_per_env_runner
        if not 0 < args.runner_loss_slack < n:
            raise SystemExit("--runner-loss-slack must be below --num-env-runners")
        if fragment == 'auto':          # what RLlib's auto gives for the FULL batch
            fragment = -(-train_batch // (n * per))
        train_batch = int(fragment) * per * (n - args.runner_loss_slack)
        print(f"MARK runner_loss_slack={args.runner_loss_slack} fragment={fragment} "
              f"round={int(fragment) * per * n} threshold={train_batch}", flush=True)
    ckpt_dir = args.checkpoint_dir or os.path.join("checkpoints", args.run_name)
    from .data import resolve_task_config
    if args.allow_data_change:
        cfg.get("task", {}).pop("data_identity", None)
    cfg, _ = resolve_task_config(cfg)
    resume_path, prior_meta = resume_metadata(ckpt_dir, cfg, explicit=args.resume,
                                             allow_data_change=args.allow_data_change)
    args.resume = resume_path is not None
    meta_path = os.path.join(ckpt_dir, "meta.json")
    os.environ.setdefault("CURRICULUM_PROGRESS_FILE", meta_path)
    atomic_json({"total_steps": prior_meta.get("total_steps", 0)}, meta_path)
    atomic_json(public_config(cfg), os.path.join(ckpt_dir, "run_config.json"))

    register_env("ngl-znav", make_env_creator(cfg, vector_mode=args.vector))

    ray.init(include_dashboard=False, log_to_driver=True, ignore_reinit_error=True,
             **({"object_store_memory": int(args.object_store_gb * 2**30)}
                if args.object_store_gb else {}))

    vectorize_mode = (
        "sync" if args.num_envs_per_env_runner <= 1 else "vector_entry_point"
    )
    config = (
        PPOConfig()
        .environment("ngl-znav")
        .framework("torch")
        .env_runners(
            num_env_runners=args.num_env_runners,
            num_envs_per_env_runner=args.num_envs_per_env_runner,
            gym_env_vectorize_mode=vectorize_mode,
            num_gpus_per_env_runner=args.num_gpus_per_env_runner,
            num_cpus_per_env_runner=args.num_cpus_per_env_runner,
            rollout_fragment_length=(
                int(fragment)
                if str(fragment).isdigit()
                else fragment
            ),
            sample_timeout_s=args.sample_timeout_s,
            batch_mode=pc.get('batch_mode', 'truncate_episodes'),
        )
        # Learner stays LOGICALLY separated (local learner in the driver;
        # weights broadcast to runners each iter) — --learner-gpu only moves
        # its arithmetic to the GPU. PPO here is synchronous, so every
        # sampler idles during the update; on CPU that phase matched the
        # sampling phase (~50% duty cycle, native run 870742 measured 47 of
        # 116 available sps). Browser-era default stays CPU.
        .learners(num_learners=0,
                  num_gpus_per_learner=1 if args.learner_gpu else 0,
                  local_gpu_idx=args.learner_gpu_idx)
        # Escalation ladder for browser glitches at 32-browsers/GPU density:
        #   transient  -> absorbed by ResilientStepWrapper (step truncates, reset
        #                 retries 3x) so they never reach RLlib.
        #   persistent -> a runner whose browsers stay broken (observed: leaked
        #                 VRAM after the watchdog SIGKILLs hung Chromes -> new
        #                 browsers can't get a GPU context -> ALL 16 fail reset).
        # For persistent failure we must restart the whole EnvRunner *actor*
        # (fresh PROCESS frees the leaked VRAM). restart_failed_sub_environments
        # =True recreated the vector-env IN-PLACE, which can't free VRAM and spun
        # in an infinite recreate loop (job 845537 stalled iter 180 @ 2 sps). So:
        # keep it False and let restart_failed_env_runners do the process restart.
        .fault_tolerance(
            restart_failed_sub_environments=False,
            restart_failed_env_runners=True,
        )
        .training(
            train_batch_size=train_batch,
            minibatch_size=min(pc.get("sgd_minibatch_size", 256), train_batch),
            num_epochs=pc.get("num_sgd_iter", 4),
            gamma=pc.get("gamma", 0.99),
            lambda_=pc.get("lambda", 0.95),
            clip_param=pc.get("clip_param", 0.2),
            lr=(args.lr or pc.get("lr", 3.0e-4)),
            kl_target=pc.get("kl_target", 0.01),
            # float or [[timestep, value], ...] schedule (see config comment)
            entropy_coeff=pc.get("entropy_coeff", 0.0),
        )
        .debugging(seed=cfg.get("seed"))
    )
    if args.obs == "dino":
        from ray.rllib.core.rl_module.rl_module import RLModuleSpec

        from .policies import HierarchicalPPOModule

        config = config.rl_module(
            rl_module_spec=RLModuleSpec(
                module_class=HierarchicalPPOModule,
                model_config=cfg.get("model", {}),
            )
        )

    if cfg.get('diagnostics', {}).get('click_credit', False):
        from .click_credit import AddClickOutcomes, ClickCreditLearner
        config.learners(learner_class=ClickCreditLearner)
        config.training(learner_connector=lambda obs_space, action_space: AddClickOutcomes(
            boundary=cfg.get('diagnostics', {}).get('boundary_credit', False)))

    algo = config.build_algo() if hasattr(config, "build_algo") else config.build()

    # ---- resume ------------------------------------------------------------
    import json

    wandb_id = None
    if resume_path is not None:
        print(f"[train] resuming from {resume_path}")
        algo.set_state(load_checkpoint(resume_path))
        wandb_id = prior_meta.get("wandb_id")

    print(f'MARK discount gamma={algo.config.gamma} lambda={algo.config.lambda_} seed={cfg.get("seed")}', flush=True)

    # R10 degraded-throughput exit: detector + cross-restart exit cap. The cap
    # lives in meta.json because each exit is a fresh process — if 3 exits in
    # 2h haven't cured it, the cause is environmental (co-tenant load, sick
    # node) and further restarts just burn progress.
    degraded_exits = list(prior_meta.get("degraded_exits", []))
    detector = None
    if args.degraded_exit:
        recent_exits = [t for t in degraded_exits if time.time() - t < 7200]
        if len(recent_exits) >= 3:
            print(
                f"[train] degraded-exit DISABLED: {len(recent_exits)} exits in 2h "
                "did not cure the degradation — environmental cause suspected; "
                "running through it",
                flush=True,
            )
        else:
            detector = DegradationDetector()

    run = wandb.init(
        project=args.wandb_project,
        name=args.run_name,
        id=wandb_id,
        resume="allow" if wandb_id else None,
        mode=args.wandb_mode,
        config={**cfg, "cli": vars(args)},
    )
    checkpointer = AsyncCheckpointer(ckpt_dir, every=args.checkpoint_every)

    # model.cell_entropy_schedule: [[lifetime_env_steps, scale], ...], piecewise
    # linear, multiplies ONLY the click-cell branch of the entropy bonus. The
    # bonus is computed on the learner, which is driver-local (num_learners=0),
    # so retuning the bound distribution class here is enough.
    cell_sched = (cfg.get("model") or {}).get("cell_entropy_schedule")
    dbl_sched = (cfg.get("model") or {}).get("dbl_entropy_schedule")
    verb_sched = (cfg.get("model") or {}).get("verb_entropy_schedule")
    lifetime_steps = int(prior_meta.get("total_steps") or 0)
    try:
        restored_steps = int(algo.metrics.peek(
            ("env_runners", "num_env_steps_sampled_lifetime"), default=lifetime_steps))
        if restored_steps > 0:
            lifetime_steps = restored_steps
    except Exception:  # noqa: BLE001
        pass

    if cfg.get('diagnostics', {}).get('preserve_resume_entropy_spike', False):
        # Experimental reproduction only; normal training restores the schedule.
        print('MARK entropy_schedule legacy_resume_spike=True', flush=True)
    else:
        restored = _restore_entropy_schedule(algo, lifetime_steps)
        print(f'MARK entropy_schedule lifetime_steps={lifetime_steps} coefficients={restored}', flush=True)

    def _apply_click_entropy(steps: int, schedule, attribute: str) -> float | None:
        if not schedule:
            return None
        import numpy as np

        xs = [float(p[0]) for p in schedule]
        ys = [float(p[1]) for p in schedule]
        scale = float(np.interp(steps, xs, ys))
        setattr(algo.learner_group._learner.module["default_policy"].action_dist_cls,
                attribute, scale)
        return scale

    # ---- train loop ----------------------------------------------------------
    _empty_iters = 0
    try:
        for _ in range(args.iters):
            # Iteration-boundary marker (absolute wall ts) for aligning storm
            # onsets against learner/iteration boundaries in the event logs.
            print(f"MARK iter_start ts={time.time():.3f}", flush=True)
            cell_scale = _apply_click_entropy(lifetime_steps, cell_sched, "_cell_entropy_scale")
            dbl_scale = _apply_click_entropy(lifetime_steps, dbl_sched, "_dbl_entropy_scale")
            verb_scale = _apply_click_entropy(lifetime_steps, verb_sched, "_verb_entropy_scale")
            result = algo.train()
            it = int(result.get("training_iteration", 0))
            er = result.get("env_runners", {}) or {}
            pol = (result.get("learners", {}) or {}).get("default_policy", {}) or {}
            t_iter = result.get("time_this_iter_s")
            n_steps = er.get("num_env_steps_sampled")

            # RLlib's own phase timers (sampling / learner update / weight
            # sync / connectors): where the iteration's wall-clock goes. A
            # renderer-only probe said 32x2 envs/runner was 3.3x faster than
            # 32x1; real training measured 148 vs 147 sps (2026-09-13), so the
            # env step is not what bounds the loop -- these say what does.
            tm = result.get("timers", {}) or {}
            metrics = {
                **_scalars(er, "env_runners"),
                **_scalars(pol, "learner"),
                **{f"perf/timers/{k}": v for k, v in tm.items()
                   if isinstance(v, (int, float))},
                "perf/time_this_iter_s": t_iter,
                "perf/steps_per_s": (n_steps / t_iter) if (t_iter and n_steps) else None,
                "learner/cell_entropy_scale": cell_scale,
                "learner/dbl_entropy_scale": dbl_scale,
                "learner/verb_entropy_scale": verb_scale,
            }
            wandb.log({k: v for k, v in metrics.items() if v is not None}, step=it)
            lifetime_steps = int(er.get("num_env_steps_sampled_lifetime") or lifetime_steps)
            # Progress heartbeat every iteration — the coordinator's
            # --target-iterations completion check and its progress-stall
            # timeout both read this (REFINEMENT R1/R10).
            atomic_json(
                {
                    "iteration": it,
                    # Global env-step counter: the curriculum's step-anchored
                    # anneal reads this via $CURRICULUM_PROGRESS_FILE.
                    "total_steps": er.get("num_env_steps_sampled_lifetime"),
                    "wandb_id": run.id,
                    "run_name": args.run_name,
                    "degraded_exits": degraded_exits,
                },
                meta_path,
            )
            checkpoint_meta = {
                "config": public_config(cfg), "total_steps": lifetime_steps,
                "wandb_id": run.id, "run_name": args.run_name,
                "degraded_exits": degraded_exits,
                # Dotted --set overrides are already in the redacted config;
                # their original strings can contain inline credentials.
                "launch_args": {k: v for k, v in vars(args).items() if k != "set"},
                "iteration": it,
            }
            checkpointer.maybe_save(algo, it, meta=checkpoint_meta)
            if args.checkpoint_every and it % args.checkpoint_every == 0:
                print(f"MARK checkpoint it={it} ts={time.time():.3f}", flush=True)
            # Healthy-runner count on the iter line: v7 forensics had to
            # reconstruct "an actor was down for 100 min" from scattered
            # actor-manager warnings. Never worth failing an iteration over.
            try:
                healthy = algo.env_runner_group.num_healthy_remote_workers()
            except Exception:
                healthy = None
            print(
                f"iter {it}: return_mean={er.get('episode_return_mean')} "
                f"steps={n_steps} t={t_iter and round(t_iter, 1)}s "
                f"sps={n_steps and t_iter and round(n_steps / t_iter, 1)} "
                f"loss={pol.get('total_loss')} "
                f"H={healthy if healthy is not None else '?'}/{args.num_env_runners} "
                f"ts={time.time():.3f}",
                flush=True,
            )
            # Phase timers on their own line so a log grep can attribute the
            # iteration's seconds (sample vs learner vs sync vs connectors).
            _tm = {k: round(v, 2) for k, v in tm.items()
                   if isinstance(v, (int, float)) and v >= 0.01}
            if _tm:
                print(f"timers {it}: " + " ".join(f"{k}={v}" for k, v in
                                                 sorted(_tm.items())), flush=True)
            # Zombie guard: iterations that sample NOTHING (all runners dead
            # from a construction-time bug) used to spin silently — 19 empty
            # iters before anyone noticed (2026-08-28). Die loudly instead.
            _empty_iters = _empty_iters + 1 if not n_steps else 0
            if _empty_iters >= 3:
                print(f"MARK zombie_exit it={it} (3 consecutive zero-sample "
                      f"iterations) ts={time.time():.3f}", flush=True)
                return 44
            if detector is not None and t_iter and detector.observe(t_iter):
                degraded_exits.append(time.time())
                print(
                    f"MARK degraded_exit it={it} t_iter={t_iter:.1f}s "
                    f"baseline={detector.baseline_s:.1f}s "
                    f"n_exits={len(degraded_exits)} ts={time.time():.3f}",
                    flush=True,
                )
                # Checkpoint synchronously (off-cadence iters would otherwise
                # lose up to checkpoint_every-1 iters of samples), persist the
                # exit record, and die so the coordinator respawns us fresh.
                checkpointer.finalize()
                atomic_json(
                    checkpoint_meta,
                    os.path.join(ckpt_dir, f"ckpt_{it:06d}.json"),
                )
                atomic_json(checkpoint_meta, meta_path)
                atomic_pickle(
                    algo.get_state(),
                    os.path.join(ckpt_dir, f"ckpt_{it:06d}.pkl"),
                )
                return 43
            # --iters is an ABSOLUTE target. RLlib's training_iteration
            # resumes from the checkpoint, but this loop used to count
            # RELATIVE iterations — a resumed run trained --iters MORE
            # (native-v9-test overran 740 -> 764+ before being caught).
            if it >= args.iters:
                print(f"MARK target_reached it={it} iters={args.iters} "
                      f"ts={time.time():.3f}", flush=True)
                break
    finally:
        checkpointer.finalize()
        wandb.finish()
        algo.stop()
        ray.shutdown()
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
