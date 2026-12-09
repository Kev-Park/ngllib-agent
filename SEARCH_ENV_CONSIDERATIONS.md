# SEARCH_ENV_CONSIDERATIONS

Design-assumption log for the segmentation-error **search environment** (agent
finds proofreading-worthy sites on rolled-back FlyWire objects). Append-only:
each section is dated; revisit assumptions when evidence arrives. Companion
probes: `scripts/harvest_edit_history.py`, `scripts/probe_historical_roots.py`,
`scripts/probe_snapshot_date.py`; pilot data `edit_sites_pilot.parquet`.

## 2026-09-14 — Verified data-source facts

- Edit histories are tied to **operation_ids** on the **root-id lineage DAG**.
  Root ids are version handles (retired by every edit); **supervoxels and the
  op coordinates are the persistent substrate** — coordinates are absolute in
  the immutable voxel frame and mean the same location forever.
- Change log carries `before_root_ids` / `after_root_ids` / user affiliation
  directly. Historical roots resolve (`get_leaves`) and their **meshes serve**
  via the same graphene source the native renderer uses (verified: 51,585-vert
  mesh for a pre-edit root). Root@timestamp resolution
  (`get_roots(sv, timestamp=T)`) works on the public datastack.
- **Coordinate gotcha**: ChunkedGraph op coords are 16×16×40 nm voxels —
  ×4 in x/y to reach the 4×4×40 skeleton grid (harvester converts at source).
- `flywire_public` has **no L2-cache service** → spawn points for historical
  roots come from **mesh vertices** (fetched anyway; subsample for spread).
  Lab-production l2cache is *inferred* available, unverified — ask the lab.
- Pilot (200 eval-pool neurons): 16,391 op coordinates, 194/200 roots, median
  9 ops/neuron (q25 4 / q75 20 / max 142), 70% splits / 30% merges. Edit-site
  z-fraction ~uniform (median 0.58) — not the old z-max task.
- Frozen-date sweep: edits-after-T per neuron median 9/8/6/1/0 and ≥3-flag
  coverage 86/81/73/44/6 % for T = 2020-10 / 2021-06 / 2022-01 / 2022-09 /
  2023-06. **Early states are mostly OVER-segmented (small fragments later
  merged in)**; no merge-monster in the size@T sample (max ~2,200 L2 nodes).

## 2026-09-14 — Task design decisions (v1)

- **World**: one global frozen timestamp T per bank (candidate band
  2020-10 … 2022-01; early T maximizes flags). Objects = roots@T, size-banded
  by L2 count (min ~50: excludes degenerate stubs whose whole extent is inside
  ε of their own flags; max ~3,000: merge-monster/VRAM insurance).
- **Flags**: the flattened global annotation table (all op coordinates, no
  time-gating — USER DECISION), spatially joined per object at bank-build
  time (flag must lie on the object's geometry). The geometric join
  incidentally drops most temporally-invalid flags (revert chains reference
  geometry absent at T). Static files throughout; zero runtime API calls.
- **Detection mechanism**: **declare verb** (new head; hierarchical policy
  already supports variable verb counts). **Terminate on successful
  declaration or TimeLimit; wrong declares NEVER terminate** (they cost a
  small fixed penalty and the episode continues — terminating wrong declares
  would let a random policy self-terminate at step 1 and kill search
  learning). Success = declare within ε of an on-object flag; ε in **nm**
  (anisotropy-scaled ×(4,4,40)), ~3 µm primary with 1.5/3/6 µm reported.
  Rationale vs alternatives: dwell-K was the fallback (no spam equilibrium,
  zero new heads) — terminate-on-success declare keeps the existing
  success@budget eval apparatus verbatim while adding precision-from-
  wrong-declares for free. The fixed-N multi-flag variant (non-terminating
  correct declares, once-per-flag redemption, P/R metrics) is specified as
  v1.1 if recall-style training is wanted.
- **Penalty schedule**: small fixed FP penalty (~-0.02 vs +1.0 success) —
  stationary objective, readable return curves. Verb-collapse risk (v7 zoom
  lesson) is low because wrong declares don't terminate and per-head entropy
  normalization keeps the verb explored. **Penalty ANNEALING is reserved for
  the phase-2 precision fine-tune** (short horizon, on a search-competent
  checkpoint), not used from scratch.
- **Shaping**: Δ(distance to nearest flag), success bonus on terminal
  declare. TimeLimit with the standard dual-budget (300/600) reporting.

## 2026-09-14 — Found-state tracking: DEFERRED (USER DECISION)

**v1 trains on a fully static candidate set — no filtering of completed/found
states.** Rationale: with batch ≈ 4k steps (~15–40 episodes/iter) and a bank
of ≥ ~2–5k objects, a full run (~20k episodes) visits each object ~4× under
different spawns/orientations/zooms — per-flag memorization is out of scale,
and same-batch "conflicts" (two episodes on one object per update window)
are ~6 %/iter at B=5k and harmless (one iteration of reward staleness).

- **REQUIRED EVAL (build with v1)**: track whether successful identifications
  are **biased toward a specific subset** — find-rate concentration per flag,
  per object, and per op-type (split vs merge; size/era strata). This is the
  tripwire that decides whether any dynamic mechanism is ever needed.
- **If easy-error bias emerges**: preferred remedy is **curriculum over
  successively NEWER frozen states** (train on later T banks where presumably
  the easy errors are already fixed and remaining flags are harder) — cheap,
  since every state pre-exists as a real root and bank-building is a re-join.
- Dynamic alternatives analyzed and shelved:
  - *Flag retirement (neutral zones)*: found flags pay 0 / don't terminate
    (never penalize — that trains the detector to ignore real errors). Exact
    mastery correspondence, no geometry change; world never visibly cleans up.
  - *Chronological pointer-advance*: advance an object one lineage state per
    refresh; aggregate curriculum, mastery↔removal correspondence broken;
    each advance requires a spatial re-join (geometry changes). Implement as
    periodic offline bank refresh (driver-side found events → rewrite bank →
    providers reload via mtime), never live cross-worker state.
  - *Advance-to-found-op* (jump to the youngest state incorporating the found
    edit): drains fast — each find consumes ~half the remaining flags →
    object exhausted in ~3–4 successful finds (median-9-op objects); fine for
    one run at B≥5k, a drained-object sampling problem for small banks or
    multi-run reuse (drained objects must rotate out of sampling).

## 2026-09-14 — Out-of-order / specific-edit states

Stored roots exist only along the true edit sequence; "state@T + only op_k"
is synthesizable per op type:

- **Merge ops: essentially free** — load BOTH parties' roots at T in the
  segment list; the union renders as the freshly-merged object (seam and all).
- **Split ops: possible with real work** — recover the cut's partition from
  the after-roots' leaf sets ∩ A@T's leaves, then assemble a custom object
  from per-L2-chunk mesh fragments (graphene meshing is L2-granular
  underneath). A bank-builder capability, not a config flag. Deferred until
  something needs it.

## 2026-09-17 — Rendering pre-edit states: Chrome vs Simulator backend

Worked out (the hard way, via ngl.flywire.ai) how to *display* a historical
pre-edit object. It splits the two backends sharply.

**NG-link facts** (ngl.flywire.ai = the datastack's `viewer_site`; reference
generator `scripts/gen_search_error_links.py`, START/EVAL pairs):
- Source `graphene://https://prodv1.flywire-daf.com/segmentation/1.0/flywire_public`.
  CAVE's `segmentation_source()` returns the alias `prod.flywire-daf.com`,
  which is **server-only**; the browser host is **prodv1**. **No `middleauth+`
  prefix** in a logged-in browser — that path returns empty ("HTTP error 0");
  `middleauth+` is only for token/CloudVolume contexts.
- Layer type must be **`segmentation_with_graph`** (vanilla NG's
  `segmentation` is rejected).
- **Historical root IDs load directly** in `segments` — a root id pins its
  agglomeration version forever; **no `timestamp` needed** (the timestamp
  field actively interfered). Loading `before_root_ids` IS the un-fixed
  geometry.
- ngl.flywire.ai runs the **OLD NG state format**: `navigation.pose.position.
  voxelCoordinates` + `voxelSize`; the modern top-level `dimensions`/`position`
  are silently ignored.
- Graphene is **AUTH-GATED** (FlyWire login). The public precomputed snapshot
  (`gs://flywire_v141_m783`) **cannot** show pre-edit roots — only graphene can.

**Simulator backend (native renderer) — the natural fit.** It renders from
MESHES fetched via CloudVolume from the graphene source, and CloudVolume
fetches **historical-root meshes with the server-side CAVE token**
(`~/.cloudvolume/secrets/cave-secret.json`) — verified. No browser, no
middleauth handshake. The env just needs `before_root_ids` and fetches their
meshes exactly as it fetches current roots today. ⇒ **STRONGLY PREFERRED for
the edit-search training env**; the pre-edit world is a static bank of
`(before_root_ids, spawn vertices, flag coords)` and loads with zero auth
ceremony.

**Chrome backend (ChromeRenderer) — needs auth work.** Its default config
uses the public precomputed source ⇒ cannot show pre-edit roots. Rendering
them requires headless Chrome to load the graphene (`segmentation_with_graph`)
source, which is middleauth-gated. Headless has no interactive login ⇒ the
CAVE token must be injected into the browser session (cookie/localStorage) or
a token-bearing source used. ngllib's `default_middle_auth_start_url` hints at
this path, but headless token injection is **UNBUILT/UNVERIFIED** — real
fragility. (EM stays public precomputed, no auth; only segmentation needs the
token.)

**Takeaway:** build the edit-search TRAINING env on the **simulator backend**
(mesh-based, token-authed server-side). Reserve the **Chrome backend** for the
CUA-baseline comparison, where a real logged-in browser session handles
middleauth interactively — which is exactly what the CUA-baseline branch does.

## 2026-09-23 — Reset-link *content* correctness (beyond render format)

Verifying a generated pair (Pair 5 CUA miss) surfaced rules about what the
link must CONTAIN. A link can render perfectly (all the 2026-09-17 facts
satisfied) and still not pose the intended task. The render format is
necessary; these are the correctness conditions on top of it.

- **The loaded root must actually CONTAIN the marked error.** For a split op
  we load its `before_root_ids` and mark the op coord — correct because an
  op's before-root is by definition the pre-cut (still-merged) geometry.
  Sanity rule for any (root, op-coord) pair: the marked op must be either
  (a) the op whose `before_root` == the loaded root, or (b) an op in the
  loaded root's **forward** lineage (`timestamp` > root creation) — a fix
  applied later, so the error is present now. An op in the root's **ancestry**
  is already applied and is **NOT a findable error** in that state. (Pair 5's
  object carried 3 ancestor splits within 2.5–3.4 µm of the CUA's declared
  point — all already cut before the loaded root existed, invisible as errors;
  only a forward-lineage cluster ~4.5 µm away was the real target.)
- **Errors are CLUSTERS, not points.** Pair 5's real merge error was **6 split
  ops within 0.6 µm** of each other (one proofreading session); the EVAL link
  marks a single representative op coord. Scoring consequence: judge a
  declaration by **distance to the nearest op in the cluster**, not to one
  arbitrary point, and choose ε with the cluster spread in mind. (A 4.6 µm
  miss is still a miss at ε≤3 µm, but single-point scoring can otherwise be
  unfairly harsh or lucky by ~1 µm.)
- **One before-root already carries the object's full pre-fix state** for that
  op — no need to also load ancestor/descendant roots. The static bank stores
  `(before_root_ids, representative op coord, and the same-session op-cluster
  coords for scoring)`.
- **Validation recipe** (per candidate op; all server-side via CAVE, no
  browser): `get_tabular_change_log(before_root)` → ancestry;
  `get_latest_roots(before_root)` + its change log → forward ops (keep those
  with `timestamp` > root-creation); `get_operation_details` → coords
  (×(4,4,1) to the 4×4×40 grid). Confirm the target op is same-op-or-forward,
  and gather same-session neighbouring ops as the error cluster. Reference:
  the Pair 5 walk-through used exactly these three calls.

## 2026-12-04 — SCOPE NOTE: v630 → v783 is a TOY case (USER DECISION)

The current environment uses the two public precomputed snapshots as its only
states, purely for simplicity: **v630** (Mar 2023, error state) and **v783**
(Sep 2023, fixed state). Edits between them are grouped into edit-connected
units, each shown either at v630 (its errors visible, all labelled) or at v783
(every merge/split made); train/eval flips which units are erroneous
(`scripts/build_search_bank.py`; raw store from `scripts/crawl_edit_history.py`
at `/scratch/kp0374/flywire_edit_store`).

**This lacks the majority of the data.** Of the 2.56M recorded edits
(2019-07 → 2023-09) only ~195–231k (8–9.5%) come after v630; the other ~91% —
the bulk of proofreading, including the early, plentiful errors — are already
applied in v630 and never appear. The remaining errors are late-stage
(~62% missing merges) and may be systematically subtler.

**For full-fidelity, generalizable proofreading-agent training or evaluation,
use custom precomputed volumes** built at earlier times (supervoxel chunks
relabelled to roots@T, plus meshes for those roots), so the flip can run
between any pair of states the store covers. The store already holds every
edit, so this needs no re-crawl — only the volume build (region-scoped is the
realistic first step). Results on the v630 → v783 toy case should not be
reported as general proofreading performance.

## 2026-12-04 — Bank construction: what the visual test caught

Built by `scripts/build_search_bank.py` from the raw store; current output
`/scratch/kp0374/search_bank_v630_sv3d` (20,032 units, 80/20 by unit; 7,118
flip-eligible; 8,038 train / 2,039 eval evident sites in eligible units,
~75% merges). Lessons, each found by rendering real labels:

- **Change-log root lists are lineage-relative.** A split's `after_root_ids`
  holds only the piece on the crawled root's lineage; op details `roots` has
  all created roots (op 2833717: 1 vs 2). The raw store keeps full details
  JSON, which is what made this recoverable.
- **Units must be built from supervoxels, not root lists.** The tabular
  change log omits undo/redo edits, so units built from edit root lists stay
  fragmented (34% had latest roots outside the unit even after the fix
  above). Units = components of the graph linking each edit supervoxel's
  object at v630 (both window ends) to its object now.
- **Two giant units** (~42k and ~18k edits) chain many neurons; units over
  1,000 edits are never flipped (`--max-unit-ops`).
- **Per-site render check on the real m630/m783 labels** gates eligibility:
  edit points on the unit (each at its OWN section — a single median section
  mis-tested 44% of sites), no m630 object leaking out of the unit, and a
  visible partition change. 77% of candidate sites pass.
- **Flip is exact at full resolution, not at coarse mips.** Independent check
  on 150 random eligible sites: leak 0 at 16 nm (8 and 16 µm windows), but
  10% of sites at 32 nm, because m630 and m783 were downsampled independently.
  Renderer rule at coarse mips: show an m630 label only if it is one of the
  unit's own v630 objects, else m783.
- Visual check: `Seung Lab/out/2026-12-04_v630-v783-unit-flip-check-v2-random-sites.png`.

## 2026-12-09 — Production bank = exact-time v630 (USER DECISION); whole-history bank deferred

**Current environment: the exact-time v630 local bank** (`/scratch/kp0374/search_bank_v630_exact/local_bank`,
71,872 train / 18,468 eval accepted sites, 0 gate errors, env-only smoke PASS; default in
`configs/native_flip_search.yaml`). We stay on it until we move off the v630/v783 snapshots
and precompute our own volumes and meshes.

A whole-history supervoxel bank was also built and passes the same env smoke
(`/scratch/kp0374/search_bank_sv/full`, 885,979 train / 242,164 eval; run with
`env.flip.sv_url` + `search.gate: null`, smoke `SV=1`). **Issue to resolve before using it —
error co-location.** Drawing every human correction at once makes errors cluster: within the
3 µm success radius, a true error has 2+ OTHER errors 65% of the time (mean 5); only 18% are
alone (v630: 50% alone, 25% have 2+). So "is there an error at my location" would match
several errors at once and a success would not identify one. At a 1 µm radius 65% are alone
(v630: 90%). Errors cluster where proofreaders worked (random points: 72% have none within
3 µm). Options when we get there: thin the drawn set to a minimum spacing (~2x eps), shrink
eps, or score precision against the chance rate. Measurement: `Seung Lab` session 2026-12-09.

Also deferred to the own-mesh step: **~760k sub-L2 edits** (moved piece is the majority of
no level-2 fragment, so no L2-assembled mesh is possible; median ~3 supervoxels). Measure
their visibility before building supervoxel-volume meshing; do NOT draw them 2D-only (2D/3D
disagreement would leak the answer).

Edit provenance (checked 2026-12-09): all 300 editors in the store are human-paced (median gap
5–44 s, peak <= 49 edits/min); accepted sites are 87% lab proofreaders, 7% Eyewire, 5% one
very high-volume lab account, 2% unaffiliated/unmatched. The store holds the edit history of
neurons later marked proofread (crawl seeded from `proofread_neurons`), not every FlyWire edit.

## Open items

- Lab asks: full operation-log export (avoids the ~5-day full-corpus API
  crawl; a 2–5k-object bank is a ~5 h polite crawl meanwhile); production
  datastack access / l2cache availability.
- Choose T (probe favors 2020-10…2022-01) and the size band; build the bank
  builder (roots@T + mesh prefetch to local store + spawn-vertex subsample +
  flag spatial join) and the reward/termination factory pair + declare verb.
- Eval pool: frozen (object@T, spawn, flags) set built from held-out neurons
  (training bank must exclude the 200-neuron eval pool).
- Phase 2 (later): declare-precision fine-tune with annealed FP penalty and
  terminate-on-declare switched in late.
