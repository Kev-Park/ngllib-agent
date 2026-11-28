"""Crawl the FlyWire public proofreading history into a raw, T-agnostic edit store.

Stage 1 of the search-env data pipeline (SEARCH_ENV_CONSIDERATIONS.md,
2026-11-28): pull everything once, keep it close to the API's own shape, and
derive banks (frozen time T, sites, spawns) later by re-processing this store.
Nothing here depends on T, so no bank decision forces a re-crawl.

Store layout under --out (append-only shards; safe to kill and resume):

    changelog/part-*.parquet   every change-log row of every crawled root, all
                               columns as returned (+ crawled_root)
    lineage/part-*.parquet     raw lineage graph (+ op ids) for roots whose
                               change-log endpoint fails server-side
    ops/part-*.parquet        one row per operation_id: the raw
                               get_operation_details JSON plus parsed columns
                               (coords in RAW 16x16x40 nm units, edges as
                               supervoxel pairs)
    roots/part-*.parquet       per crawled root: status, error, n_ops, is_latest,
                               latest roots, root creation timestamp
    meta.json                  datastack, sources, versions, args, root-list
                               hash, crawl window -> the store's sync point

Roots that are no longer the latest version get their latest descendants
queued too (--follow-latest), so edits made after the seed list was frozen are
captured. Retries back off on 429/5xx/connection errors; detail requests that
fail as too large are split in half.

    uv run --no-sync python scripts/crawl_edit_history.py \
        --roots-table proofread_neurons --roots-from segment_positions.parquet \\
        --out /scratch/kp0374/flywire_edit_store
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pyarrow as pa
import pyarrow.parquet as pq

RETRY_STATUS = (429, 500, 502, 503, 504)
DETAIL_BATCH = 50          # >~300 ops per request returned 502/414 (2026-11-28 probe)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def with_retry(fn, *, tries=5, base=2.0):
    """Call fn(); back off on throttling / server / connection errors."""
    for k in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 — classify below, re-raise the rest
            code = getattr(getattr(e, "response", None), "status_code", None)
            transient = code in RETRY_STATUS or code is None and (
                "Connection" in type(e).__name__ or "Timeout" in type(e).__name__)
            if not transient or k == tries - 1:
                raise
            time.sleep(base ** k + random.random())


# Explicit schemas: a shard whose column happens to be all-null must not infer
# a `null` type, or the shards stop reading as one dataset.
ROOTS_SCHEMA = pa.schema([
    ("root_id", pa.int64()), ("crawled_at", pa.string()), ("status", pa.string()),
    ("error", pa.string()), ("n_ops", pa.int64()), ("is_latest", pa.bool_()),
    ("latest_roots", pa.string()), ("root_ts", pa.string())])
LINEAGE_SCHEMA = pa.schema([("root_id", pa.int64()), ("raw_json", pa.string()),
                            ("op_ids", pa.string())])
OPS_SCHEMA = pa.schema([("operation_id", pa.int64()), ("raw_json", pa.string()),
                        ("added_edges", pa.string()), ("removed_edges", pa.string()),
                        ("source_coords", pa.string()), ("sink_coords", pa.string())])


def write_shard(out: str, kind: str, rows: list[dict], idx: int,
                schema: pa.Schema | None = None) -> None:
    if not rows:
        return
    if schema is None:   # changelog: every column string except the two ids
        keys = list(dict.fromkeys(k for r in rows for k in r))
        schema = pa.schema([(k, pa.int64() if k in ("operation_id", "crawled_root")
                             else pa.string()) for k in keys])
    d = os.path.join(out, kind)
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, f".part-{idx:06d}.tmp")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), tmp)
    os.replace(tmp, os.path.join(d, f"part-{idx:06d}.parquet"))   # atomic


def read_col(out: str, kind: str, cols: list[str]) -> list[dict]:
    d = os.path.join(out, kind)
    if not os.path.isdir(d):
        return []
    rows: list[dict] = []
    for f in sorted(os.listdir(d)):
        if f.endswith(".parquet"):
            rows.extend(pq.read_table(os.path.join(d, f), columns=cols).to_pylist())
    return rows


def next_shard_index(out: str) -> int:
    hi = -1
    for kind in ("changelog", "lineage", "ops", "roots"):
        d = os.path.join(out, kind)
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.startswith("part-"):
                    hi = max(hi, int(f[5:11]))
    return hi + 1


def cell(v) -> str | None:
    """Change-log cell -> string (lists/arrays as JSON; everything else str)."""
    if v is None:
        return None
    if hasattr(v, "tolist"):
        v = v.tolist()
    if isinstance(v, (list, tuple, dict)):
        return json.dumps(v, default=str)
    return str(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots-from", action="append", default=[],
                    help="parquet with a root_id column (repeatable; unioned)")
    ap.add_argument("--roots-table", action="append", default=[],
                    help="materialization table whose pt_root_id/root_id seeds the crawl "
                         "(repeatable; e.g. proofread_neurons)")
    ap.add_argument("--mat-version", type=int, default=783)
    ap.add_argument("--out", required=True)
    ap.add_argument("--datastack", default="flywire_fafb_public")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--shard-roots", type=int, default=500)
    ap.add_argument("--limit", type=int, default=0,
                    help="freeze only the first N seed roots (smoke; use a separate --out)")
    ap.add_argument("--follow-latest", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    import caveclient
    from caveclient import CAVEclient

    os.makedirs(args.out, exist_ok=True)
    client = CAVEclient(args.datastack)
    cg = client.chunkedgraph

    # The seed list is frozen into the store on the first run; resumes read it
    # back so a store is always the crawl of exactly one root list.
    seed_path = os.path.join(args.out, "seed_roots.parquet")
    if os.path.exists(seed_path):
        seed = [int(x) for x in pq.read_table(seed_path).column("root_id").to_pylist()]
    else:
        if not (args.roots_from or args.roots_table):
            ap.error("first run needs --roots-from and/or --roots-table")
        seed_src: list[tuple[int, str]] = []
        for p in args.roots_from:
            seed_src += [(int(r), f"file:{os.path.basename(p)}") for r in
                         pq.read_table(p, columns=["root_id"]).column("root_id").to_pylist()]
        for t in args.roots_table:
            df = with_retry(lambda: client.materialize.query_table(
                t, materialization_version=args.mat_version))
            col = "pt_root_id" if "pt_root_id" in df.columns else "root_id"
            seed_src += [(int(r), f"table:{t}@v{args.mat_version}") for r in df[col]]
            print(f"[crawl] table {t}@v{args.mat_version}: {len(df)} rows", flush=True)
        first: dict[int, str] = {}
        for r, s in seed_src:
            if r and r not in first:
                first[r] = s
        seed = list(first)
        if args.limit:
            seed = seed[: args.limit]
        pq.write_table(pa.Table.from_pylist(
            [{"root_id": r, "source": first[r]} for r in seed],
            schema=pa.schema([("root_id", pa.int64()), ("source", pa.string())])), seed_path)
    seed_hash = hashlib.sha256(",".join(map(str, sorted(seed))).encode()).hexdigest()[:16]

    meta_path = os.path.join(args.out, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {
        "datastack": args.datastack,
        "segmentation_source": client.info.segmentation_source(),
        "viewer_site": client.info.viewer_site(),
        "caveclient_version": caveclient.__version__,
        "seed_sources": {"files": [os.path.abspath(p) for p in args.roots_from],
                         "tables": args.roots_table, "mat_version": args.mat_version},
        "seed_roots": len(seed), "seed_hash": seed_hash,
        "sync_point": "public FlyWire release (v783 materialization); public "
                      "ChunkedGraph edits end ~2023-08-31 per the 2026-11-28 probe",
        "coord_units": "source/sink coords RAW ChunkedGraph voxels (16x16x40 nm); "
                       "x4 in x/y for the 4x4x40 NG grid",
        "timestamp_units": "change-log timestamp = ms since epoch (UTC)",
        "runs": [],
    }
    if meta["seed_hash"] != seed_hash:
        print(f"[crawl] REFUSING: seed list differs from the store's "
              f"({meta['seed_hash']} vs {seed_hash}); use a new --out", flush=True)
        return 2
    run = {"started": now_iso(), "args": vars(args)}
    meta["runs"].append(run)

    def save_meta():
        with open(meta_path + ".tmp", "w") as f:
            json.dump(meta, f, indent=2)
        os.replace(meta_path + ".tmp", meta_path)

    save_meta()

    # Resume: a root counts as done only if its LATEST record is ok (errored
    # roots are retried; the roots table keeps every attempt, last one wins).
    last: dict[int, str] = {}
    follow: set[int] = set()
    for r in read_col(args.out, "roots", ["root_id", "status", "latest_roots"]):
        last[int(r["root_id"])] = r["status"]
        if r["latest_roots"]:
            follow.update(int(x) for x in json.loads(r["latest_roots"]))
    done_roots = {r for r, s in last.items() if s == "ok"}
    done_ops = {int(r["operation_id"]) for r in read_col(args.out, "ops", ["operation_id"])}
    logged_ops = {int(r["operation_id"])
                  for r in read_col(args.out, "changelog", ["operation_id"])}
    for r in read_col(args.out, "lineage", ["op_ids"]):
        logged_ops.update(int(x) for x in json.loads(r["op_ids"]))
    backfill = sorted(logged_ops - done_ops)      # details lost to earlier failures
    todo = seed + (sorted(follow) if args.follow_latest else [])
    queue = list(dict.fromkeys(r for r in todo if r not in done_roots))
    queued = set(todo) | done_roots
    shard = next_shard_index(args.out)
    print(f"[crawl] seed={len(seed)} already_done={len(done_roots)} todo={len(queue)} "
          f"ops_known={len(done_ops)} backfill_ops={len(backfill)} shard_start={shard}",
          flush=True)

    t_start, n_done, n_err = time.time(), 0, 0

    def lineage_fallback(r: int) -> dict:
        # Some roots' change-log endpoint fails server-side ("fastremap.unique
        # only supports integer types", HTTP 500; the plain change log returns
        # 0 ops) although their lineage graph holds the full history (2026-11-28:
        # 88-41k nodes). Keep the raw lineage graph; each node records the
        # operation that created it, so the ops are recoverable from it, and
        # before/after roots from its links.
        g = with_retry(lambda: cg.get_lineage_graph(r))
        ops = sorted({int(n["operation_id"]) for n in g.get("nodes", [])
                      if n.get("operation_id") is not None})
        return {"root_id": r, "raw_json": json.dumps(g, default=str),
                "op_ids": json.dumps(ops)}

    def crawl_root(r: int):
        rec = {"root_id": r, "crawled_at": now_iso(), "status": "ok", "error": None,
               "n_ops": 0, "is_latest": None, "latest_roots": None, "root_ts": None}
        rows, lin = [], None
        try:
            try:
                df = with_retry(lambda: cg.get_tabular_change_log(r))[r]
            except Exception as e:  # noqa: BLE001
                if "fastremap" not in str(e):
                    raise
                lin = lineage_fallback(r)
                rec["error"] = "changelog endpoint failed; history from lineage graph"
                rec["n_ops"] = len(json.loads(lin["op_ids"]))
                df = None
            if df is not None:
                rec["n_ops"] = len(df)
                for rec_row in df.to_dict(orient="records"):
                    row = {k: cell(v) for k, v in rec_row.items()}
                    row["operation_id"] = int(rec_row["operation_id"])
                    row["crawled_root"] = r
                    rows.append(row)
            rec["is_latest"] = bool(with_retry(lambda: cg.is_latest_roots([r]))[0])
            if not rec["is_latest"]:
                rec["latest_roots"] = json.dumps(
                    [int(x) for x in with_retry(lambda: cg.get_latest_roots(r))])
            ts = with_retry(lambda: cg.get_root_timestamps([r]))[0]
            rec["root_ts"] = ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
        except Exception as e:  # noqa: BLE001 — record and keep crawling; retried on resume
            rec["status"], rec["error"] = "error", f"{type(e).__name__}: {e}"[:300]
            rows, lin = [], None   # never store partial history for an errored root
        return rec, rows, lin

    def fetch_details(op_ids: list[int]) -> dict:
        try:
            return with_retry(lambda: cg.get_operation_details(op_ids))
        except Exception as e:  # noqa: BLE001
            code = getattr(getattr(e, "response", None), "status_code", None)
            if len(op_ids) > 1 and code in (414, 500, 502, 504):
                h = len(op_ids) // 2      # too large / heavy -> split
                return {**fetch_details(op_ids[:h]), **fetch_details(op_ids[h:])}
            print(f"[crawl] details failed for {len(op_ids)} ops: {e}"[:200], flush=True)
            return {}

    def op_row(op_id: int, d: dict) -> dict:
        # raw_json keeps every field the server returned; the rest are
        # convenience copies for the bank builder.
        return {
            "operation_id": op_id,
            "raw_json": json.dumps(d, default=str),
            "added_edges": json.dumps(d.get("added_edges"), default=str),
            "removed_edges": json.dumps(d.get("removed_edges"), default=str),
            "source_coords": json.dumps(d.get("source_coords"), default=str),
            "sink_coords": json.dumps(d.get("sink_coords"), default=str),
        }

    def details_for(ex, op_ids: list[int]) -> list[dict]:
        chunks = [op_ids[i:i + DETAIL_BATCH] for i in range(0, len(op_ids), DETAIL_BATCH)]
        out = []
        for det in ex.map(fetch_details, chunks):
            out.extend(op_row(int(k), v) for k, v in det.items())
        return out

    with ThreadPoolExecutor(args.workers) as ex:
        if backfill:
            op_rows = details_for(ex, backfill)
            write_shard(args.out, "ops", op_rows, shard, OPS_SCHEMA)
            shard += 1
            done_ops.update(r["operation_id"] for r in op_rows)
            print(f"CRAWL backfill ops={len(op_rows)}/{len(backfill)}", flush=True)
        while queue:
            batch, queue = queue[: args.shard_roots], queue[args.shard_roots:]
            results = list(ex.map(crawl_root, batch))
            root_rows, log_rows, lin_rows, new_ops = [], [], [], {}
            for rec, rows, lin in results:
                root_rows.append(rec)
                log_rows.extend(rows)
                if lin is not None:
                    lin_rows.append(lin)
                    for op in json.loads(lin["op_ids"]):
                        if op not in done_ops:
                            new_ops[op] = None
                if rec["status"] == "error":
                    n_err += 1
                if args.follow_latest and rec["latest_roots"]:
                    for lr in json.loads(rec["latest_roots"]):
                        if lr not in queued:
                            queued.add(lr)
                            queue.append(lr)
                for row in rows:
                    if row["operation_id"] not in done_ops:
                        new_ops[row["operation_id"]] = None
            op_rows = details_for(ex, list(new_ops))
            done_ops.update(r["operation_id"] for r in op_rows)
            missing = len(new_ops) - len(op_rows)   # refetched by the next run's backfill
            # Order: changelog, ops, then roots — a root is only "done" once its
            # log and (attempted) details are on disk.
            write_shard(args.out, "changelog", log_rows, shard)
            write_shard(args.out, "lineage", lin_rows, shard, LINEAGE_SCHEMA)
            write_shard(args.out, "ops", op_rows, shard, OPS_SCHEMA)
            write_shard(args.out, "roots", root_rows, shard, ROOTS_SCHEMA)
            shard += 1
            n_done += len(batch)
            el = time.time() - t_start
            print(f"CRAWL progress roots_done={n_done} queue={len(queue)} "
                  f"ops_total={len(done_ops)} new_ops={len(op_rows)} ops_missing={missing} "
                  f"root_errors={n_err} rate={n_done / el:.2f} roots/s elapsed={el / 3600:.2f}h",
                  flush=True)

    run["finished"] = now_iso()
    run["roots_done"], run["root_errors"], run["ops_total"] = n_done, n_err, len(done_ops)
    save_meta()
    print(f"CRAWL_DONE roots={n_done} errors={n_err} ops={len(done_ops)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
