# Search task design — PROPOSAL, pending review (2026-12-06)

Status: nothing below is implemented. Rendering (flip), bank and flip tables
are done (`SEARCH_ENV_CONSIDERATIONS.md`, 2026-12-04 / 12-05 sections). This
is the task built on them. The declare action is a new policy head, so the
architecture needs sign-off before code (standing rule).

## What an episode is

- **World**: the whole FlyWire volume rendered through the phase's flip table
  (train or eval). Every segment is visible in 2D (show-all, or
  `not_selected_alpha` once something is selected); 3D shows selected
  segments. Flipped units/groups show their v630 errors; everything else is
  at v783. Exploration is unbounded.
- **Targets**: every evident site of the phase's flipped units/groups — the
  agent may find ANY of them; no designated error.
- **Start**: spawn on a flipped unit's object (a mesh vertex), at a distance
  from its nearest target drawn from a curriculum band; the unit's objects
  start selected so 3D shows them. (Alternative: spawn anywhere — far sparser
  reward; see Q1.)

## Action: declare

- New verb **declare** (no arguments) in the hierarchical policy's verb head;
  argument heads are masked for it, like the other argument-free verbs.
- Location = the **crosshair** (viewer position) — user decision 2026-11-28.
- Verb count 5 → 6 changes the action space (as xs_zoom did). Options: retire
  old checkpoints, or warm-start from zmaxleft-v7 by extending the verb head
  with a freshly initialised row (Q5).

## Reward and termination

| Event | Reward | Episode |
|---|---|---|
| declare within ε of a target site (nearest site point; ε = 3 µm, anisotropy-scaled; report 1.5/3/6) | +1 | ends (v1) |
| declare within ε of a neutral zone (only if Q4 = neutral zones) | 0 | continues |
| any other declare (fixed geometry, hidden or no error) | −0.02 | continues |
| step budget (300 / 600) | 0 | truncated |

Optional shaping: potential-based, Φ = −(distance from crosshair to the
nearest target) / scale, set to zero on the finding step (Q3). Multi-find
(non-terminating correct declares, each site paid once) is the v1.1 variant (Q2).

Runtime cost: nearest-site query over the phase's target points (KD-tree built
once per phase) — microseconds; no CAVE calls during episodes.

## Evaluation

- Eval phase table (train units fixed, eval units erroneous), held-out spawn
  set, n ≥ 200 episodes, statistics per `project_eval_statistics_tiers`.
- Metrics: success@300/600, precision (correct / all declares), steps to
  first find, find-rate by kind (merge / split), size and region (bias
  tracking, required since 2026-09-14), and **declares at train-site
  locations** (fixed during eval: a memorization probe).
- Toy-case caveat (2026-12-04): v630 → v783 results are not general
  proofreading performance.

## Implementation pieces

1. Agent `FlipSearchProvider`: phase table + bank → spawn states, task_info
   (target site points, neutral zones), curriculum.
2. Agent reward/termination factories reading the declare verb and the
   crosshair.
3. Policy: declare verb + masking; ngllib action space untouched (declare maps
   to a no-op env step, flagged to the factories).
4. Eval script + bias report.

## Questions for review

1. Spawn: anchored near a flipped unit (curriculum on distance) or anywhere?
2. v1 terminate on first find, or multi-find?
3. Shaping on or off?
4. Recovered giant-unit groups: 10,077 target roles were blocked by 36,109
   visible-but-non-evident sites. Treat those as neutral zones (0 reward) to
   recover them, or keep blocking (875 recovered sites)?
5. Warm-start from zmaxleft-v7 (extended verb head) or train from scratch?
6. Giant units' groups were assigned to train with their unit (eval got 0
   recovered sites). Split groups 80/20 at group level instead?
