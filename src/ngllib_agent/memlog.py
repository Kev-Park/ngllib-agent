"""Per-runner memory breakdown for soaks: off unless NGL_MEM_LOG_S is set.

Every NGL_MEM_LOG_S seconds a runner prints one `MEMSTAT` line: its RSS split
(anonymous / file-mapped / shared -- Ray's object store shows up as shared),
glibc's heap (in use vs free-but-held), torch's CUDA allocator, and each
env's renderer caches (`SimulatorRenderer.memory_stats`). Read alongside the
job's per-process GPU totals, it says which of them a growing runner is.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import time

_PERIOD = float(os.environ.get("NGL_MEM_LOG_S", "0") or 0)
_last = time.monotonic()


def _rss_mb() -> dict[str, int]:
    out = {}
    with open("/proc/self/status") as f:
        for line in f:
            k, _, v = line.partition(":")
            if k in ("VmRSS", "RssAnon", "RssFile", "RssShmem"):
                out[k] = int(v.split()[0]) >> 10
    return out


def _heap_mb() -> dict[str, int]:
    class MallInfo2(ctypes.Structure):
        _fields_ = [(n, ctypes.c_size_t) for n in
                    ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks",
                     "uordblks", "fordblks", "keepcost")]
    try:
        fn = ctypes.CDLL("libc.so.6").mallinfo2
        fn.restype = MallInfo2
        m = fn()
        return {"heap_used": m.uordblks >> 20, "heap_free": m.fordblks >> 20, "mmapped": m.hblkhd >> 20}
    except (OSError, AttributeError):      # not glibc >= 2.33
        return {}


def tick(envs) -> None:
    """Call once per vector step; prints at most every NGL_MEM_LOG_S seconds."""
    global _last
    if not _PERIOD or time.monotonic() - _last < _PERIOD:
        return
    _last = time.monotonic()
    rec: dict = {"pid": os.getpid(), **_rss_mb(), **_heap_mb()}
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        rec["torch_alloc"] = torch.cuda.memory_allocated() >> 20
        rec["torch_reserved"] = torch.cuda.memory_reserved() >> 20
    rec["envs"] = []
    for env in envs:
        stats = getattr(getattr(env.unwrapped, "_renderer", None), "memory_stats", None)
        if stats is not None:
            rec["envs"].append(stats())
    print("MEMSTAT " + json.dumps(rec), flush=True)
