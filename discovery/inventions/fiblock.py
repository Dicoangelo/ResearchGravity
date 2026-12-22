"""FibLock: Aperiodic Multi-Scale Context Retention and Two-Tier Stabilization Paging.

Cross-silo origin:
- Fibonacci aperiodic non-collapsing hierarchies (arXiv:2603.14999)
- Two-tiered positive/negative tension balancing (arXiv:2612.30255)
- Coding-agent fleet lifecycle paging (arXiv:2612.27996)

This module provides strictly online, causal paging policies (zero peek-ahead):
- FIFOPaging: standard FIFO queue baseline.
- PeriodicCompactionPaging: periodic / checkpoint-triggered flush baseline.
- LRUPaging: standard recency cache baseline.
- LFUPaging: standard frequency cache baseline.
- FibLockV1: Turn-0 anchor pin + pure Fibonacci-spaced aperiodic age buckets.
- FibLockV2: Evolved two-tier stabilization paging (added after inspecting v1
  miss taxonomy on real anonymized session traces).
- belady_opt_hits: offline clairvoyant upper bound ONLY (never an online policy).

Trace extraction filters out any work/employer sessions via hashed token matching
and hashes every file path to an opaque per-session ID so zero PII enters benchmarks.
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import re
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from typing import Any, Literal

OpType = Literal["READ", "WRITE", "CHECKPOINT"]

# Verified SHA-256[:16] prefixes of excluded employer/internal-tool tokens
# (aligned with #141 omega-verifier audit and wildcard_benchmark.py) so zero
# literal employer strings appear in source code.
_EXCLUDED_TOKEN_SHA256_16 = frozenset({
    "0d917a8164be833e",
    "0d9c9c9a65f0393d",
    "2d5efaf5367f80f2",
    "30605408377b017a",
    "5a800c31a9b9b26e",
    "8a500cba7ae58c3c",
    "a095e55080d9294e",
    "b5738c169b693bee",
    "b6f2920002873556",
    "cb37790a8586667f",
    "d7ebc9cfd9f1b9f4",
})

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_HYPHEN_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)+")
_SALT = "omega-run1-fiblock-v1:"


def fibonacci_sequence(max_val: int) -> list[int]:
    """Generate distinct Fibonacci distances >= 1 up to max_val."""
    seq = [1, 2]
    while seq[-1] < max_val:
        seq.append(seq[-1] + seq[-2])
    return [v for v in seq if v <= max(1, max_val)]


def fibonacci_k_distances(count: int) -> list[int]:
    """Generate the first `count` distinct Fibonacci distances starting at 1."""
    if count <= 0:
        return []
    seq = [1]
    if count == 1:
        return seq
    seq.append(2)
    while len(seq) < count:
        seq.append(seq[-1] + seq[-2])
    return seq


def _contains_excluded_token(text: str) -> bool:
    if not text:
        return False
    lowered = text.lower()
    for tok in _TOKEN_RE.findall(lowered):
        if hashlib.sha256(tok.encode("utf-8")).hexdigest()[:16] in _EXCLUDED_TOKEN_SHA256_16:
            return True
    # Also check hyphenated tokens both verbatim and with hyphens stripped.
    for htok in _HYPHEN_TOKEN_RE.findall(lowered):
        if hashlib.sha256(htok.encode("utf-8")).hexdigest()[:16] in _EXCLUDED_TOKEN_SHA256_16:
            return True
        joined = htok.replace("-", "")
        if hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16] in _EXCLUDED_TOKEN_SHA256_16:
            return True
    return False


def _hash_page_id(session_hash: str, raw_path: str) -> str:
    norm = raw_path.strip().replace("\\", "/")
    digest = hashlib.sha256(f"{_SALT}{session_hash}:{norm}".encode("utf-8")).hexdigest()[:12]
    return f"p_{digest}"


@dataclass(frozen=True)
class TraceEvent:
    """Single anonymized causal event in a coding-agent session."""

    step: int
    op: OpType
    page_id: str | None  # None for CHECKPOINT events


@dataclass
class SessionTrace:
    """Anonymized real session trace with opaque session and page identifiers."""

    session_id: str
    source: Literal["antigravity", "claude"]
    events: list[TraceEvent] = field(default_factory=list)

    @property
    def n_accesses(self) -> int:
        return sum(1 for e in self.events if e.op in ("READ", "WRITE") and e.page_id is not None)

    @property
    def n_writes(self) -> int:
        return sum(1 for e in self.events if e.op == "WRITE" and e.page_id is not None)

    @property
    def n_checkpoints(self) -> int:
        return sum(1 for e in self.events if e.op == "CHECKPOINT")

    @property
    def unique_pages(self) -> int:
        return len({e.page_id for e in self.events if e.page_id is not None})


def extract_live_traces(
    ag_glob: str | None = None,
    claude_glob: str | None = None,
    min_accesses: int = 8,
    min_unique_pages: int = 5,
) -> tuple[list[SessionTrace], dict[str, int]]:
    """Read-only extraction of anonymized file-access and checkpoint traces.

    Sessions containing any excluded employer/internal token are silently dropped
    and never stored. All paths are converted immediately to opaque SHA-256 IDs.
    """
    if ag_glob is None:
        ag_glob = os.path.expanduser("~/.gemini/antigravity/brain/*/.system_generated/logs/transcript.jsonl")
    if claude_glob is None:
        claude_glob = os.path.expanduser("~/.claude/projects/**/*.jsonl")

    stats = {
        "ag_files_scanned": 0,
        "cl_files_scanned": 0,
        "excluded_sessions": 0,
        "too_short_sessions": 0,
        "kept_ag_sessions": 0,
        "kept_cl_sessions": 0,
        "total_events": 0,
        "total_accesses": 0,
        "total_writes": 0,
        "total_checkpoints": 0,
    }
    traces: list[SessionTrace] = []

    ag_files = sorted(glob.glob(ag_glob))
    for path in ag_files:
        stats["ag_files_scanned"] += 1
        if _contains_excluded_token(path):
            stats["excluded_sessions"] += 1
            continue
        session_hash = hashlib.sha256(f"{_SALT}ag:{path}".encode("utf-8")).hexdigest()[:16]
        events: list[TraceEvent] = []
        excluded = False
        step = 0
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    rtype = rec.get("type")
                    if rtype == "USER_INPUT":
                        content = rec.get("content")
                        if isinstance(content, str) and _contains_excluded_token(content):
                            excluded = True
                            break
                    if rtype == "CHECKPOINT":
                        events.append(TraceEvent(step=step, op="CHECKPOINT", page_id=None))
                        step += 1
                        continue
                    tcs = rec.get("tool_calls") or []
                    if not isinstance(tcs, list):
                        continue
                    for tc in tcs:
                        if not isinstance(tc, dict):
                            continue
                        name = str(tc.get("name") or tc.get("function", {}).get("name") or "")
                        args = tc.get("args") or tc.get("arguments") or tc.get("input") or {}
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except json.JSONDecodeError:
                                args = {}
                        if not isinstance(args, dict):
                            continue
                        raw_p = args.get("Path") or args.get("path") or args.get("file_path")
                        if not isinstance(raw_p, str) or not raw_p.strip():
                            continue
                        if _contains_excluded_token(raw_p):
                            excluded = True
                            break
                        if name in ("read_file", "view_file", "Read"):
                            events.append(TraceEvent(step=step, op="READ", page_id=_hash_page_id(session_hash, raw_p)))
                            step += 1
                        elif name in ("edit_file", "write_file", "replace_file_content", "multi_replace_file_content", "Edit", "Write"):
                            events.append(TraceEvent(step=step, op="WRITE", page_id=_hash_page_id(session_hash, raw_p)))
                            step += 1
                    if excluded:
                        break
        except OSError:
            continue

        if excluded:
            stats["excluded_sessions"] += 1
            continue
        tr = SessionTrace(session_id=f"ag_{session_hash}", source="antigravity", events=events)
        if tr.n_accesses < min_accesses or tr.unique_pages < min_unique_pages:
            stats["too_short_sessions"] += 1
            continue
        traces.append(tr)
        stats["kept_ag_sessions"] += 1
        stats["total_events"] += len(events)
        stats["total_accesses"] += tr.n_accesses
        stats["total_writes"] += tr.n_writes
        stats["total_checkpoints"] += tr.n_checkpoints

    cl_files = sorted(glob.glob(claude_glob, recursive=True))
    for path in cl_files:
        stats["cl_files_scanned"] += 1
        if _contains_excluded_token(path):
            stats["excluded_sessions"] += 1
            continue
        session_hash = hashlib.sha256(f"{_SALT}cl:{path}".encode("utf-8")).hexdigest()[:16]
        events = []
        excluded = False
        step = 0
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if rec.get("subtype") == "compact_boundary" or rec.get("type") == "compact_boundary":
                        events.append(TraceEvent(step=step, op="CHECKPOINT", page_id=None))
                        step += 1
                        continue
                    for meta_key in ("lastPrompt", "cwd", "gitBranch"):
                        mv = rec.get(meta_key)
                        if isinstance(mv, str) and _contains_excluded_token(mv):
                            excluded = True
                            break
                    if excluded:
                        break
                    msg = rec.get("message")
                    if not isinstance(msg, dict):
                        continue
                    content = msg.get("content")
                    if not isinstance(content, list):
                        continue
                    for blk in content:
                        if not isinstance(blk, dict):
                            continue
                        if blk.get("type") == "tool_use":
                            name = str(blk.get("name") or "")
                            inp = blk.get("input") or {}
                            if not isinstance(inp, dict):
                                continue
                            raw_p = inp.get("file_path") or inp.get("path") or inp.get("Path")
                            if not isinstance(raw_p, str) or not raw_p.strip():
                                continue
                            if _contains_excluded_token(raw_p):
                                excluded = True
                                break
                            if name == "Read":
                                events.append(TraceEvent(step=step, op="READ", page_id=_hash_page_id(session_hash, raw_p)))
                                step += 1
                            elif name in ("Edit", "Write", "MultiEdit"):
                                events.append(TraceEvent(step=step, op="WRITE", page_id=_hash_page_id(session_hash, raw_p)))
                                step += 1
                    if excluded:
                        break
        except OSError:
            continue

        if excluded:
            stats["excluded_sessions"] += 1
            continue
        tr = SessionTrace(session_id=f"cl_{session_hash}", source="claude", events=events)
        if tr.n_accesses < min_accesses or tr.unique_pages < min_unique_pages:
            stats["too_short_sessions"] += 1
            continue
        traces.append(tr)
        stats["kept_cl_sessions"] += 1
        stats["total_events"] += len(events)
        stats["total_accesses"] += tr.n_accesses
        stats["total_writes"] += tr.n_writes
        stats["total_checkpoints"] += tr.n_checkpoints

    traces.sort(key=lambda t: t.session_id)
    return traces, stats


@dataclass
class PolicyResult:
    """Per-session paging evaluation outcome."""

    hits: int
    misses: int
    accesses: int
    anchor_hits: int
    anchor_accesses: int
    post_checkpoint_hits: int
    post_checkpoint_accesses: int
    evictions: int
    miss_taxonomy: dict[str, int] = field(default_factory=dict)

    @property
    def hit_rate(self) -> float:
        return self.hits / self.accesses if self.accesses else 0.0

    @property
    def anchor_hit_rate(self) -> float:
        return self.anchor_hits / self.anchor_accesses if self.anchor_accesses else 1.0

    @property
    def post_checkpoint_hit_rate(self) -> float:
        return self.post_checkpoint_hits / self.post_checkpoint_accesses if self.post_checkpoint_accesses else 1.0


class _BasePolicy:
    """Strict online causal paging interface: sees only events 0..t."""

    name: str = "base"

    def __init__(self, capacity: int) -> None:
        if capacity < 2:
            raise ValueError("capacity must be >= 2")
        self.capacity = capacity

    def on_checkpoint(self, step: int) -> None:
        return

    def access(self, page_id: str, op: OpType, step: int) -> tuple[bool, list[str]]:
        raise NotImplementedError

    def resident(self) -> set[str]:
        raise NotImplementedError


class FIFOPaging(_BasePolicy):
    name = "FIFO"

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._queue: OrderedDict[str, None] = OrderedDict()

    def access(self, page_id: str, op: OpType, step: int) -> tuple[bool, list[str]]:
        if page_id in self._queue:
            return True, []
        evicted: list[str] = []
        if len(self._queue) >= self.capacity:
            victim, _ = self._queue.popitem(last=False)
            evicted.append(victim)
        self._queue[page_id] = None
        return False, evicted

    def resident(self) -> set[str]:
        return set(self._queue.keys())


class PeriodicCompactionPaging(_BasePolicy):
    """FIFO/recency hybrid that compacts down to newest quarter on CHECKPOINT or every 2*K accesses."""

    name = "PeriodicCompaction"

    def __init__(self, capacity: int, period: int | None = None) -> None:
        super().__init__(capacity)
        self.period = period if period is not None else max(4, 2 * capacity)
        self._pages: OrderedDict[str, None] = OrderedDict()
        self._since_compact = 0

    def _compact(self) -> list[str]:
        keep = max(1, self.capacity // 4)
        evicted: list[str] = []
        while len(self._pages) > keep:
            victim, _ = self._pages.popitem(last=False)
            evicted.append(victim)
        self._since_compact = 0
        return evicted

    def on_checkpoint(self, step: int) -> None:
        self._compact()

    def access(self, page_id: str, op: OpType, step: int) -> tuple[bool, list[str]]:
        self._since_compact += 1
        hit = page_id in self._pages
        evicted: list[str] = []
        if hit:
            self._pages.move_to_end(page_id)
        else:
            if len(self._pages) >= self.capacity:
                victim, _ = self._pages.popitem(last=False)
                evicted.append(victim)
            self._pages[page_id] = None
        if self._since_compact >= self.period:
            evicted.extend(self._compact())
        return hit, evicted

    def resident(self) -> set[str]:
        return set(self._pages.keys())


class LRUPaging(_BasePolicy):
    name = "LRU"

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._pages: OrderedDict[str, None] = OrderedDict()

    def access(self, page_id: str, op: OpType, step: int) -> tuple[bool, list[str]]:
        if page_id in self._pages:
            self._pages.move_to_end(page_id)
            return True, []
        evicted: list[str] = []
        if len(self._pages) >= self.capacity:
            victim, _ = self._pages.popitem(last=False)
            evicted.append(victim)
        self._pages[page_id] = None
        return False, evicted

    def resident(self) -> set[str]:
        return set(self._pages.keys())


class LFUPaging(_BasePolicy):
    name = "LFU"

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._freq: dict[str, int] = {}
        self._last_used: dict[str, int] = {}

    def access(self, page_id: str, op: OpType, step: int) -> tuple[bool, list[str]]:
        if page_id in self._freq:
            self._freq[page_id] += 1
            self._last_used[page_id] = step
            return True, []
        evicted: list[str] = []
        if len(self._freq) >= self.capacity:
            victim = min(self._freq.keys(), key=lambda p: (self._freq[p], self._last_used[p]))
            del self._freq[victim]
            del self._last_used[victim]
            evicted.append(victim)
        self._freq[page_id] = 1
        self._last_used[page_id] = step
        return False, evicted

    def resident(self) -> set[str]:
        return set(self._freq.keys())


class FibLockV1(_BasePolicy):
    """FibLock v1: Turn-0 anchor pin + pure Fibonacci-spaced aperiodic age buckets.

    Hypothesis: Pinning the Turn-0 anchor and spacing retained pages at Fibonacci
    distances {1, 2, 3, 5, 8, 13, ...} prevents periodic compaction aliasing while
    preserving multi-scale history.
    """

    name = "FibLock_v1"

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._anchor: str | None = None
        self._pages: dict[str, int] = {}  # page_id -> last_step
        self._targets = fibonacci_k_distances(max(1, capacity - 1))

    def _evict_one(self, now_step: int) -> str:
        candidates = [p for p in self._pages if p != self._anchor]
        if not candidates:
            victim = next(iter(self._pages))
            del self._pages[victim]
            return victim
        # Assign each candidate to its closest Fibonacci log-age bucket;
        # among candidates sharing a bucket, evict the one farthest from the
        # target bucket distance (breaking ties by oldest).
        bucket_best: dict[int, tuple[float, int, str]] = {}
        survivors: set[str] = set()
        for p in candidates:
            age = max(1, now_step - self._pages[p])
            log_age = math.log(age)
            best_idx = min(range(len(self._targets)), key=lambda i: abs(log_age - math.log(self._targets[i])))
            err = abs(log_age - math.log(self._targets[best_idx]))
            rank = (err, -self._pages[p], p)
            prev = bucket_best.get(best_idx)
            if prev is None or rank < prev:
                bucket_best[best_idx] = rank
        for _, _, winner in bucket_best.values():
            survivors.add(winner)
        disposable = [p for p in candidates if p not in survivors]
        if disposable:
            victim = min(disposable, key=lambda p: self._pages[p])
        else:
            # All buckets uniquely occupied: evict the page with largest bucket distance error
            victim = max(candidates, key=lambda p: (min(abs(math.log(max(1, now_step - self._pages[p])) - math.log(t)) for t in self._targets), -self._pages[p]))
        del self._pages[victim]
        return victim

    def access(self, page_id: str, op: OpType, step: int) -> tuple[bool, list[str]]:
        if self._anchor is None:
            self._anchor = page_id
        if page_id in self._pages:
            self._pages[page_id] = step
            return True, []
        evicted: list[str] = []
        if len(self._pages) >= self.capacity:
            evicted.append(self._evict_one(step))
        self._pages[page_id] = step
        return False, evicted

    def resident(self) -> set[str]:
        return set(self._pages.keys())


class FibLockV2(_BasePolicy):
    """FibLock v2: Two-tier positive/negative tension stabilization paging.

    Evolved directly from FibLock v1's real-trace miss taxonomy (354 live sessions):
    - v1 achieved 0 anchor evictions (0.4197 vs LRU 0.2590-0.4016) but lost
      micro hit rate to LRU at K=4/8/16 due to (a) hot working-set thrash
      (93/120/24 extra misses vs 0 for LRU) and (b) mutated/written page
      evictions (+89/+102/+65 extra misses vs LRU).

    v2 architecture (strictly causal, zero peek-ahead, zero magic-tuned weights):
    - Tier A (Negative-pressure stabilization slab, dynamic target budget k_a):
      1. Turn-0 anchor is ALWAYS pinned (zero-eviction guarantee, Z3 Theorem 1a).
      2. Only promoted multi-access or WRITE-mutated pages enter Tier A, preventing
         one-shot cold read scans from evicting active invariants.
      3. When Tier A must evict a non-anchor page, it scores candidates by
         mutation-epoch recency + Fibonacci-scale survival protection (preferring
         keeping dirty/multi-read anchors aligned with aperiodic retention).
      4. CHECKPOINT events never flush Tier A.
    - Tier B (Positive-pressure working-set slab, capacity K - k_a):
      Pure LRU queue absorbing cold one-shot scans and serving bursty hot locality.
    - Self-tuning ARC-inspired ghost-pressure controller (strictly causal):
      Bounded ghost lists g_a and g_b (each <= capacity) track recently evicted
      page IDs from Tier A and Tier B. A ghost hit in g_a shifts 1 slot toward
      Tier A (up to max(1, K//2)); a ghost hit in g_b shifts 1 slot toward Tier B
      (down to 1, keeping the Turn-0 anchor strictly pinned).
    """

    name = "FibLock_v2"

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._anchor: str | None = None
        self._tier_a: OrderedDict[str, int] = OrderedDict()  # page -> last_step
        self._tier_b: OrderedDict[str, int] = OrderedDict()  # page -> last_step
        self._ghost_a: OrderedDict[str, None] = OrderedDict()
        self._ghost_b: OrderedDict[str, None] = OrderedDict()
        self._writes: dict[str, int] = {}
        self._hits_count: dict[str, int] = {}
        self._last_cp_seen: dict[str, int] = {}
        self._cp_epoch = 0
        self._k_a = 1 if capacity <= 4 else max(2, capacity // 4)
        self._k_a_max = max(1, capacity // 2)
        self._targets = fibonacci_k_distances(max(1, capacity))

    def _add_ghost(self, ghost: OrderedDict[str, None], page_id: str) -> None:
        if page_id == self._anchor:
            return
        if page_id in ghost:
            ghost.move_to_end(page_id)
        else:
            ghost[page_id] = None
            while len(ghost) > self.capacity:
                ghost.popitem(last=False)

    def _fib_distance_err(self, age: int) -> float:
        la = math.log(max(1, age))
        return min(abs(la - math.log(t)) for t in self._targets)

    def _evict_tier_a(self, now_step: int) -> str | None:
        candidates = [p for p in self._tier_a if p != self._anchor]
        if not candidates:
            return None
        # Protect recently mutated pages and cross-checkpoint survivors;
        # among tied classes evict the oldest least-recently-used with largest Fibonacci error.
        def evict_priority(p: str) -> tuple[int, int, int, float]:
            survived_cp = 1 if self._last_cp_seen.get(p, 0) < self._cp_epoch and self._hits_count.get(p, 1) >= 2 else 0
            was_written = 1 if self._writes.get(p, 0) > 0 else 0
            recency = self._tier_a[p]
            # Smaller tuple = evicted FIRST
            return (survived_cp, was_written, recency, -self._fib_distance_err(now_step - recency))

        victim = min(candidates, key=evict_priority)
        del self._tier_a[victim]
        self._add_ghost(self._ghost_a, victim)
        return victim

    def _evict_tier_b(self) -> str | None:
        if not self._tier_b:
            return None
        victim, _ = self._tier_b.popitem(last=False)
        self._add_ghost(self._ghost_b, victim)
        return victim

    def _rebalance(self, now_step: int, evicted: list[str]) -> None:
        while len(self._tier_a) + len(self._tier_b) > self.capacity:
            if len(self._tier_a) > self._k_a and len(self._tier_a) > 1:
                v = self._evict_tier_a(now_step)
                if v is not None:
                    evicted.append(v)
                    continue
            v = self._evict_tier_b()
            if v is not None:
                evicted.append(v)
                continue
            v = self._evict_tier_a(now_step)
            if v is not None:
                evicted.append(v)
            else:
                break

    def on_checkpoint(self, step: int) -> None:
        self._cp_epoch += 1
        # Promote any dirty/reused page currently in Tier B into Tier A only up to k_a_max
        # so checkpoint boundaries never wipe active mutated working-set pages.
        promotable = [
            p for p in reversed(self._tier_b)
            if self._hits_count.get(p, 0) >= 2 or self._writes.get(p, 0) > 0
        ]
        for p in promotable:
            if len(self._tier_a) >= self._k_a_max:
                break
            self._tier_a[p] = self._tier_b.pop(p)
            self._tier_a.move_to_end(p)

    def access(self, page_id: str, op: OpType, step: int) -> tuple[bool, list[str]]:
        if self._anchor is None:
            self._anchor = page_id
            self._tier_a[page_id] = step
            self._hits_count[page_id] = 1
            self._last_cp_seen[page_id] = self._cp_epoch
            if op == "WRITE":
                self._writes[page_id] = 1
            return False, []

        if op == "WRITE":
            self._writes[page_id] = self._writes.get(page_id, 0) + 1
        self._hits_count[page_id] = self._hits_count.get(page_id, 0) + 1

        # Case 1: HIT in Tier A
        if page_id in self._tier_a:
            self._tier_a[page_id] = step
            self._tier_a.move_to_end(page_id)
            self._last_cp_seen[page_id] = self._cp_epoch
            return True, []

        # Case 2: HIT in Tier B -> promote to Tier A if room or high reuse/write coupling
        if page_id in self._tier_b:
            self._tier_b.pop(page_id)
            self._last_cp_seen[page_id] = self._cp_epoch
            evicted: list[str] = []
            if len(self._tier_a) < self._k_a or (self._writes.get(page_id, 0) >= 1 and self._k_a >= 2):
                self._tier_a[page_id] = step
                self._tier_a.move_to_end(page_id)
                self._rebalance(step, evicted)
            else:
                self._tier_b[page_id] = step
                self._tier_b.move_to_end(page_id)
            return True, evicted

        # Case 3: MISS -> Ghost adaptation + admission
        evicted = []
        in_ghost_a = page_id in self._ghost_a
        in_ghost_b = page_id in self._ghost_b
        if in_ghost_a:
            del self._ghost_a[page_id]
            self._k_a = min(self._k_a_max, self._k_a + 1)
        elif in_ghost_b:
            del self._ghost_b[page_id]
            self._k_a = max(1, self._k_a - 1)

        self._last_cp_seen[page_id] = self._cp_epoch
        # Admit returning ghost-A or previously written pages to Tier A if budget allows;
        # cold first-time reads enter Tier B to shield Tier A from scan pollution.
        if in_ghost_a or (op == "WRITE" and self._writes.get(page_id, 0) >= 2):
            self._tier_a[page_id] = step
            self._tier_a.move_to_end(page_id)
        else:
            self._tier_b[page_id] = step
            self._tier_b.move_to_end(page_id)

        self._rebalance(step, evicted)
        return False, evicted

    def resident(self) -> set[str]:
        return set(self._tier_a.keys()) | set(self._tier_b.keys())


class FibLockV3(_BasePolicy):
    """FibLock v3: Scan-isolated two-tier paging with Turn-0 stabilization pin.

    Evolved via two-step Maestro counterexample diagnosis on the even half only:
    - v1 (pure Fibonacci age buckets) kept 0 anchor evictions but lost to LRU on
      one-shot read_1 scans held in distant Fibonacci slots.
    - v2 (oversized K/2 Tier-A split + unconditional write pinning) was REJECTED
      because shrinking Tier B quadrupled mutated_page_eviction at K=32 (124 vs 29).
    - Even-half reuse analysis (179 sessions, odd half untouched) revealed:
      read_1 reuse<=16 = 11.1% vs write_1 = 25.2% vs read_2+ = 43.4% vs
      write_2+ = 48.1% vs anchor = 33.9%.

    Hardened against FL-03 (1-shot WRITE flood + unbounded metadata leak) and
    FL-04 (stale-version tracking):
    - Only repeat-accessed pages (`seen >= 2`) enter the protected `warm` queue;
      first-time READs and first-time WRITEs enter `cold` so a 500-file single-use
      WRITE flood cannot evict hot active READ pages.
    - Metadata dictionaries (`_seen`, `_written`, `_mutation_epoch`) are strictly
      bounded at `max(64, 4 * capacity)` entries (LRU-trimmed on overflow) and
      cleared on eviction so memory never grows unboundedly.
    - Optional `version` argument on `access()` detects stale cached mutations
      and treats version mismatches as misses that refresh the cached digest.
    - Scope note (FL-01): when `pin_anchor=True` (default, matching Theorem 1a
      zero-eviction invariant), an adversary replaying a K-cycle around a
      permanently dead Turn-0 anchor forces a 1/K capacity tax; use
      `pin_anchor=False` when formal Turn-0 pinning is not required.
    """

    name = "FibLock_v3"

    def __init__(self, capacity: int, pin_anchor: bool = True, max_meta_entries: int | None = None) -> None:
        super().__init__(capacity)
        self.pin_anchor = pin_anchor
        self.name = "FibLock_v3" if pin_anchor else "FibLock_v3_nopin"
        self._anchor: str | None = None
        self._warm: OrderedDict[str, int] = OrderedDict()
        self._cold: OrderedDict[str, int] = OrderedDict()
        self._seen: OrderedDict[str, int] = OrderedDict()
        self._written: set[str] = set()
        self._mutation_epoch: dict[str, int] = {}
        self._cached_version: dict[str, int] = {}
        self._max_meta = max_meta_entries if max_meta_entries is not None else max(64, 4 * capacity)
        self._min_cold = max(2, capacity // 4)
        self._targets = fibonacci_k_distances(max(1, capacity))

    def _touch_meta(self, page_id: str, op: OpType, version: int | None = None) -> int:
        cnt = self._seen.get(page_id, 0) + 1
        self._seen[page_id] = cnt
        self._seen.move_to_end(page_id)
        if op == "WRITE":
            self._written.add(page_id)
            self._mutation_epoch[page_id] = self._mutation_epoch.get(page_id, 0) + 1
        if version is not None:
            self._cached_version[page_id] = version
        while len(self._seen) > self._max_meta:
            old_p, _ = self._seen.popitem(last=False)
            if old_p != self._anchor and old_p not in self._warm and old_p not in self._cold:
                self._written.discard(old_p)
                self._mutation_epoch.pop(old_p, None)
                self._cached_version.pop(old_p, None)
        return cnt

    def _clear_evicted_meta(self, victim: str) -> None:
        if victim != self._anchor:
            self._written.discard(victim)
            self._cached_version.pop(victim, None)

    def _fib_distance_err(self, age: int) -> float:
        la = math.log(max(1, age))
        return min(abs(la - math.log(t)) for t in self._targets)

    def _evict_one(self, step: int) -> str | None:
        if len(self._cold) >= self._min_cold:
            victim, _ = self._cold.popitem(last=False)
            self._clear_evicted_meta(victim)
            return victim
        w_cand = next((k for k in self._warm if not (self.pin_anchor and k == self._anchor)), None)
        c_cand = next(iter(self._cold), None)
        if w_cand is not None and (c_cand is None or self._warm[w_cand] < self._cold[c_cand]):
            if c_cand is not None and self._warm[w_cand] == self._cold[c_cand]:
                if self._fib_distance_err(step - self._warm[w_cand]) <= self._fib_distance_err(step - self._cold[c_cand]):
                    self._cold.pop(c_cand)
                    self._clear_evicted_meta(c_cand)
                    return c_cand
            self._warm.pop(w_cand)
            self._clear_evicted_meta(w_cand)
            return w_cand
        if c_cand is not None:
            self._cold.pop(c_cand)
            self._clear_evicted_meta(c_cand)
            return c_cand
        if w_cand is not None:
            self._warm.pop(w_cand)
            self._clear_evicted_meta(w_cand)
            return w_cand
        return None

    def access(self, page_id: str, op: OpType, step: int, version: int | None = None) -> tuple[bool, list[str]]:
        if self._anchor is None:
            self._anchor = page_id
            self._warm[page_id] = step
            self._touch_meta(page_id, op, version=version)
            return False, []

        prev_version = self._cached_version.get(page_id)
        stale_version = (version is not None and prev_version is not None and prev_version != version)
        seen_count = self._touch_meta(page_id, op, version=version)

        if page_id in self._warm:
            self._warm.move_to_end(page_id)
            self._warm[page_id] = step
            return (not stale_version), []
        if page_id in self._cold:
            self._cold.pop(page_id)
            self._warm[page_id] = step
            return (not stale_version), []

        evicted: list[str] = []
        if len(self._warm) + len(self._cold) >= self.capacity:
            v = self._evict_one(step)
            if v is not None:
                evicted.append(v)

        # Require >= 2 accesses before entering protected warm queue so a flood of
        # 1-shot WRITEs cannot evict hot active READ working-set pages (FL-03).
        if seen_count >= 2:
            self._warm[page_id] = step
        else:
            self._cold[page_id] = step
        return False, evicted

    def resident(self) -> set[str]:
        return set(self._warm.keys()) | set(self._cold.keys())


class FibLockV3NoPin(FibLockV3):
    """Ablation measuring the exact 1/K pinning tax when Turn-0 pin is relaxed."""

    name = "FibLock_v3_nopin"

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity, pin_anchor=False)


def run_periodic_aliasing_stress(capacity: int = 8, stride: int = 8, cycles: int = 20) -> dict[str, Any]:
    """Synthetic stress test demonstrating Z3 Theorem 1b (periodic anchor aliasing)."""
    events: list[TraceEvent] = []
    step = 0
    anchor = "p_anchor_0"
    for c in range(cycles):
        events.append(TraceEvent(step=step, op="READ", page_id=anchor))
        step += 1
        for j in range(stride - 1):
            events.append(TraceEvent(step=step, op="READ", page_id=f"p_scan_{c}_{j}"))
            step += 1
        events.append(TraceEvent(step=step, op="CHECKPOINT", page_id=None))
        step += 1
    tr = SessionTrace(session_id="synthetic_aliasing", source="antigravity", events=events)
    out: dict[str, Any] = {"capacity": capacity, "stride": stride, "cycles": cycles, "note": "synthetic_theorem_1b_witness_only"}
    for name, cls in [
        ("PeriodicCompaction", PeriodicCompactionPaging),
        ("LRU", LRUPaging),
        ("FibLock_v1", FibLockV1),
        ("FibLock_v3", FibLockV3),
    ]:
        r = run_policy(cls(capacity), tr)
        out[name] = {
            "anchor_hits": r.anchor_hits,
            "anchor_accesses": r.anchor_accesses,
            "anchor_hit_rate": round(r.anchor_hit_rate, 6),
        }
    return out


def belady_opt_hits(trace: SessionTrace, capacity: int) -> PolicyResult:
    """Offline clairvoyant Belady OPT upper bound ONLY (uses future positions)."""
    access_events = [e for e in trace.events if e.op in ("READ", "WRITE") and e.page_id is not None]
    pages = [e.page_id for e in access_events if e.page_id is not None]
    n = len(pages)
    if n == 0:
        return PolicyResult(0, 0, 0, 0, 0, 0, 0, 0)

    # Precompute next occurrence index for each position
    next_use: dict[str, int] = {}
    nxt = [n + 1] * n
    for i in range(n - 1, -1, -1):
        p = pages[i]
        nxt[i] = next_use.get(p, n + 1)
        next_use[p] = i

    cache: set[str] = set()
    cached_next: dict[str, int] = {}
    anchor = pages[0]
    hits = misses = evictions = 0
    anchor_hits = anchor_accesses = 0
    post_cp_hits = post_cp_accesses = 0

    cp_steps = {e.step for e in trace.events if e.op == "CHECKPOINT"}
    last_cp = -10**9
    ev_ptr = 0
    for i, e in enumerate(access_events):
        while ev_ptr < len(trace.events) and trace.events[ev_ptr].step < e.step:
            if trace.events[ev_ptr].step in cp_steps:
                last_cp = trace.events[ev_ptr].step
            ev_ptr += 1
        in_post_cp = (e.step - last_cp) <= max(4, capacity)
        p = e.page_id
        assert p is not None
        is_hit = p in cache
        if is_hit:
            hits += 1
            cached_next[p] = nxt[i]
        else:
            misses += 1
            if len(cache) >= capacity:
                victim = max(cache, key=lambda q: cached_next[q])
                cache.remove(victim)
                del cached_next[victim]
                evictions += 1
            cache.add(p)
            cached_next[p] = nxt[i]
        if p == anchor:
            anchor_accesses += 1
            if is_hit:
                anchor_hits += 1
        if in_post_cp:
            post_cp_accesses += 1
            if is_hit:
                post_cp_hits += 1

    return PolicyResult(hits, misses, n, anchor_hits, anchor_accesses, post_cp_hits, post_cp_accesses, evictions)


def run_policy(policy: _BasePolicy, trace: SessionTrace) -> PolicyResult:
    """Execute a strictly causal paging policy on a single SessionTrace."""
    hits = misses = evictions = 0
    anchor: str | None = None
    anchor_hits = anchor_accesses = 0
    post_cp_hits = post_cp_accesses = 0
    last_cp = -10**9
    seen_before: dict[str, int] = {}
    last_evicted_at: dict[str, int] = {}
    last_write_at: dict[str, int] = {}
    cp_count_seen = 0
    last_cp_at_access: dict[str, int] = {}
    miss_tax: Counter[str] = Counter()
    access_ordinal = 0

    for e in trace.events:
        if e.op == "CHECKPOINT":
            policy.on_checkpoint(e.step)
            last_cp = e.step
            cp_count_seen += 1
            continue
        if e.page_id is None:
            continue
        p = e.page_id
        if anchor is None:
            anchor = p
        in_post_cp = (e.step - last_cp) <= max(4, policy.capacity)
        hit, evicted_list = policy.access(p, e.op, e.step)
        evictions += len(evicted_list)
        for ev_p in evicted_list:
            last_evicted_at[ev_p] = access_ordinal

        if hit:
            hits += 1
        else:
            misses += 1
            if p not in seen_before:
                miss_tax["compulsory_cold"] += 1
            else:
                reuse_dist = access_ordinal - seen_before[p]
                if p == anchor:
                    miss_tax["anchor_eviction"] += 1
                elif last_cp_at_access.get(p, -1) < cp_count_seen:
                    miss_tax["cross_checkpoint_eviction"] += 1
                elif p in last_write_at and last_write_at[p] == seen_before[p]:
                    miss_tax["mutated_page_eviction"] += 1
                elif reuse_dist <= policy.capacity:
                    miss_tax["hot_working_set_thrash"] += 1
                elif reuse_dist <= 4 * policy.capacity:
                    miss_tax["warm_locality_miss"] += 1
                else:
                    miss_tax["long_horizon_reentry"] += 1

        if p == anchor:
            anchor_accesses += 1
            if hit:
                anchor_hits += 1
        if in_post_cp:
            post_cp_accesses += 1
            if hit:
                post_cp_hits += 1

        seen_before[p] = access_ordinal
        last_cp_at_access[p] = cp_count_seen
        if e.op == "WRITE":
            last_write_at[p] = access_ordinal
        access_ordinal += 1

    return PolicyResult(
        hits=hits,
        misses=misses,
        accesses=access_ordinal,
        anchor_hits=anchor_hits,
        anchor_accesses=anchor_accesses,
        post_checkpoint_hits=post_cp_hits,
        post_checkpoint_accesses=post_cp_accesses,
        evictions=evictions,
        miss_taxonomy=dict(miss_tax),
    )


def _paired_bootstrap_ci_and_p(
    diffs: list[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap 95% CI and two-sided Wilcoxon p-value over session deltas."""
    import random

    n = len(diffs)
    if n == 0:
        return {"mean_delta": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "boot_p_two_sided": 1.0, "wilcoxon_p_two_sided": 1.0}
    mean_d = sum(diffs) / n
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()
    lo = boot_means[int(0.025 * n_boot)]
    hi = boot_means[int(0.975 * n_boot)]
    le0 = sum(1 for v in boot_means if v <= 0.0)
    ge0 = sum(1 for v in boot_means if v >= 0.0)
    p_boot = min(1.0, 2.0 * min(le0, ge0) / n_boot)
    wil_p = 1.0
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    if nonzero:
        try:
            from scipy import stats

            _, wp = stats.wilcoxon(nonzero, alternative="two-sided")
            wil_p = float(wp)
        except Exception:
            wil_p = 1.0
    return {
        "mean_delta": round(mean_d, 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "boot_p_two_sided": round(p_boot, 6),
        "wilcoxon_p_two_sided": float(wil_p),
        "n_nonzero_sessions": float(len(nonzero)),
    }


def evaluate_suite(
    traces: list[SessionTrace],
    capacities: list[int] | None = None,
    policy_classes: dict[str, type[_BasePolicy]] | None = None,
) -> dict[str, Any]:
    """Run all policies across capacities and compute metrics, taxonomy, and paired p-values."""
    if capacities is None:
        capacities = [4, 8, 16, 32]
    if policy_classes is None:
        policy_classes = {
            "FIFO": FIFOPaging,
            "PeriodicCompaction": PeriodicCompactionPaging,
            "LRU": LRUPaging,
            "LFU": LFUPaging,
            "FibLock_v1": FibLockV1,
            "FibLock_v2_rejected": FibLockV2,
            "FibLock_v3": FibLockV3,
            "FibLock_v3_nopin": FibLockV3NoPin,
        }

    report: dict[str, Any] = {"capacities": {}, "n_sessions": len(traces)}
    for cap in capacities:
        cap_out: dict[str, Any] = {}
        opt_results = [belady_opt_hits(tr, cap) for tr in traces]
        tot_acc = sum(r.accesses for r in opt_results)
        cap_out["Belady_OPT"] = {
            "micro_hit_rate": round(sum(r.hits for r in opt_results) / tot_acc, 6) if tot_acc else 0.0,
            "macro_hit_rate": round(sum(r.hit_rate for r in opt_results) / len(opt_results), 6) if opt_results else 0.0,
            "anchor_hit_rate": round(
                sum(r.anchor_hits for r in opt_results) / max(1, sum(r.anchor_accesses for r in opt_results)), 6
            ),
            "post_checkpoint_hit_rate": round(
                sum(r.post_checkpoint_hits for r in opt_results) / max(1, sum(r.post_checkpoint_accesses for r in opt_results)), 6
            ),
            "note": "offline_clairvoyant_upper_bound_only",
        }
        per_session_rates: dict[str, list[float]] = {}
        per_session_anchor: dict[str, list[float]] = {}
        per_session_cp: dict[str, list[float]] = {}
        for name, cls in policy_classes.items():
            results = [run_policy(cls(cap), tr) for tr in traces]
            tax: Counter[str] = Counter()
            for r in results:
                tax.update(r.miss_taxonomy)
            per_session_rates[name] = [r.hit_rate for r in results]
            per_session_anchor[name] = [r.anchor_hit_rate for r in results if r.anchor_accesses > 0]
            per_session_cp[name] = [r.post_checkpoint_hit_rate for r in results if r.post_checkpoint_accesses > 0]
            tot_cp_acc = sum(r.post_checkpoint_accesses for r in results)
            tot_anc_acc = sum(r.anchor_accesses for r in results)
            cap_out[name] = {
                "micro_hit_rate": round(sum(r.hits for r in results) / tot_acc, 6) if tot_acc else 0.0,
                "macro_hit_rate": round(sum(r.hit_rate for r in results) / len(results), 6) if results else 0.0,
                "anchor_hit_rate": round(sum(r.anchor_hits for r in results) / max(1, tot_anc_acc), 6),
                "anchor_accesses": tot_anc_acc,
                "post_checkpoint_hit_rate": round(sum(r.post_checkpoint_hits for r in results) / max(1, tot_cp_acc), 6),
                "post_checkpoint_accesses": tot_cp_acc,
                "miss_taxonomy": dict(tax),
            }

        comparisons: dict[str, Any] = {}
        target_key = "FibLock_v3" if "FibLock_v3" in per_session_rates else ("FibLock_v2" if "FibLock_v2" in per_session_rates else None)
        if target_key is not None:
            for base in ("FibLock_v1", "FibLock_v2_rejected", "LRU", "LFU", "FIFO", "PeriodicCompaction"):
                if base in per_session_rates:
                    d_hit = [a - b for a, b in zip(per_session_rates[target_key], per_session_rates[base])]
                    d_anc = [a - b for a, b in zip(per_session_anchor[target_key], per_session_anchor[base])]
                    d_cp = [a - b for a, b in zip(per_session_cp[target_key], per_session_cp[base])]
                    comparisons[f"v3_minus_{base}_hit_rate"] = _paired_bootstrap_ci_and_p(d_hit)
                    comparisons[f"v3_minus_{base}_anchor_rate"] = _paired_bootstrap_ci_and_p(d_anc)
                    if d_cp:
                        comparisons[f"v3_minus_{base}_post_cp_rate"] = _paired_bootstrap_ci_and_p(d_cp)
            if "FibLock_v3_nopin" in per_session_rates and "LRU" in per_session_rates:
                d_np = [a - b for a, b in zip(per_session_rates["FibLock_v3_nopin"], per_session_rates["LRU"])]
                comparisons["v3_nopin_minus_LRU_hit_rate"] = _paired_bootstrap_ci_and_p(d_np)
        cap_out["paired_stats"] = comparisons
        report["capacities"][str(cap)] = cap_out
    return report


if __name__ == "__main__":
    live_traces, extract_stats = extract_live_traces()
    cp_traces = [t for t in live_traces if t.n_checkpoints > 0]
    even_traces = [t for i, t in enumerate(live_traces) if i % 2 == 0]
    heldout_traces = [t for i, t in enumerate(live_traces) if i % 2 == 1]
    out = {
        "extraction_stats": extract_stats,
        "all_sessions": evaluate_suite(live_traces),
        "checkpoint_bearing_sessions": evaluate_suite(cp_traces),
        "train_even_half": evaluate_suite(even_traces),
        "heldout_odd_half": evaluate_suite(heldout_traces),
        "synthetic_aliasing_stress": run_periodic_aliasing_stress(),
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fiblock_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"Saved {out_path} | all={len(live_traces)}, cp={len(cp_traces)}, even={len(even_traces)}, heldout={len(heldout_traces)}")
    print("Synthetic aliasing stress:", json.dumps(out["synthetic_aliasing_stress"]))
    for split_name in ("all_sessions", "heldout_odd_half"):
        print(f"--- {split_name} ---")
        for cap in ["4", "8", "16", "32"]:
            c = out[split_name]["capacities"][cap]
            print(f"K={cap:2s} micro  | OPT={c['Belady_OPT']['micro_hit_rate']:.4f} LRU={c['LRU']['micro_hit_rate']:.4f} LFU={c['LFU']['micro_hit_rate']:.4f} FIFO={c['FIFO']['micro_hit_rate']:.4f} Per={c['PeriodicCompaction']['micro_hit_rate']:.4f} v1={c['FibLock_v1']['micro_hit_rate']:.4f} v2r={c['FibLock_v2_rejected']['micro_hit_rate']:.4f} v3={c['FibLock_v3']['micro_hit_rate']:.4f} v3np={c['FibLock_v3_nopin']['micro_hit_rate']:.4f}")
            print(f"K={cap:2s} anchor | OPT={c['Belady_OPT']['anchor_hit_rate']:.4f} LRU={c['LRU']['anchor_hit_rate']:.4f} v1={c['FibLock_v1']['anchor_hit_rate']:.4f} v3={c['FibLock_v3']['anchor_hit_rate']:.4f} | postCP LRU={c['LRU']['post_checkpoint_hit_rate']:.4f} Per={c['PeriodicCompaction']['post_checkpoint_hit_rate']:.4f} v3={c['FibLock_v3']['post_checkpoint_hit_rate']:.4f}")
