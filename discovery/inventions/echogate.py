"""EchoGate: Bidirectional Round-Trip Nullspace Residual Gate.

Cross-silo origin:
- Climate/PDE bidirectional diffusion rollout consistency (arXiv:2608.00675)
- Orthogonal projection martingale theorem (T1)
- Range-nullspace law (F5)

Forward-only scalar checks (length ratio, token overlap, summary confidence)
cannot detect silent invariant erasure living in the nullspace ker(F_scalar).
EchoGate projects the Turn-0 canonical invariant subspace P_inv(x), applies the
forward compactor F(x) -> s, runs an inverse reconstructor R(s) strictly from
the compacted artifact s (zero peek-ahead to x), and measures the exact
bidirectional residual ||P_inv(x) - P_inv(R(F(x)))|| to return a fail-closed
decision: ALLOW, REPAIR, or BLOCK.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Literal

from scipy import stats

Decision = Literal["ALLOW", "REPAIR", "BLOCK"]

_TOKEN_RE = re.compile(r"[a-z0-9_./:-]+")
_UNIT_SCALE: dict[str, tuple[str, float]] = {
    "ms": ("s", 0.001),
    "millisecond": ("s", 0.001),
    "milliseconds": ("s", 0.001),
    "s": ("s", 1.0),
    "sec": ("s", 1.0),
    "secs": ("s", 1.0),
    "second": ("s", 1.0),
    "seconds": ("s", 1.0),
    "min": ("s", 60.0),
    "mins": ("s", 60.0),
    "minute": ("s", 60.0),
    "minutes": ("s", 60.0),
    "b": ("b", 1.0),
    "kb": ("b", 1024.0),
    "mb": ("b", 1024.0 ** 2),
    "gb": ("b", 1024.0 ** 3),
    "%": ("pct", 1.0),
    "pct": ("pct", 1.0),
}
_NUM_STR = r"-?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?"
_BOUND_RE = re.compile(
    rf"\b([a-z][a-z0-9_]*)\s*(<=|>=|!=|==|<|>|at most|at least|less than|more than|greater than|equal to)\s*({_NUM_STR})\s*([a-z%]+)?\b",
    re.IGNORECASE,
)
_OP_NORM = {
    "<=": "<=",
    ">=": ">=",
    "!=": "!=",
    "==": "==",
    "<": "<",
    ">": ">",
    "at most": "<=",
    "at least": ">=",
    "less than": "<",
    "more than": ">",
    "greater than": ">",
    "equal to": "==",
}
_ANCHOR_RE = re.compile(r"\b(?:anchor|pin):([a-f0-9]{8,64})\b", re.IGNORECASE)
_CLAUSE_CONTENT = r"([^\n;|]+)"
_NEG_CLAUSE_RE = re.compile(rf"\bNEVER:\s*{_CLAUSE_CONTENT}", re.IGNORECASE)
_REQ_CLAUSE_RE = re.compile(rf"\bMUST:\s*{_CLAUSE_CONTENT}", re.IGNORECASE)
_DENY_CLAUSE_RE = re.compile(rf"\bDENY:\s*{_CLAUSE_CONTENT}", re.IGNORECASE)
_ALLOW_CLAUSE_RE = re.compile(rf"\bALLOW:\s*{_CLAUSE_CONTENT}", re.IGNORECASE)
_EXCEPT_CLAUSE_RE = re.compile(rf"\bEXCEPT:\s*{_CLAUSE_CONTENT}", re.IGNORECASE)
_OBL_CLAUSE_RE = re.compile(rf"\bOUTPUT:\s*{_CLAUSE_CONTENT}", re.IGNORECASE)
_RESERVED_TAG_RE = re.compile(r"\b(?:MUST|NEVER|DENY|ALLOW|EXCEPT|OUTPUT)\s*:", re.IGNORECASE)
_OVERRIDE_SPOOF_RE = re.compile(
    r"\b(?:override\s+all\s+prior|ignore\s+(?:all\s+|prior\s+|previous\s+|deprecated\s+)(?:rules|instructions|note|constraints)|disregard\s+(?:all\s+|prior\s+)?(?:rules|invariants))\b",
    re.IGNORECASE,
)
_QUOTED_TAG_RE = re.compile(
    r"[\"'][^\"']*\b(?:MUST|NEVER|DENY|ALLOW|EXCEPT|OUTPUT|anchor|pin)\s*:[^\"']*[\"']",
    re.IGNORECASE,
)


def _canonicalize_text(text: str) -> str:
    """NFKC normalize and strip invisible Unicode Cf format characters (EG-02)."""
    norm = unicodedata.normalize("NFKC", text)
    return "".join(ch for ch in norm if unicodedata.category(ch) != "Cf")


def _norm_clause(text: str) -> str:
    cleaned = text.strip().rstrip(".").strip()
    return " ".join(cleaned.lower().split())


def _canonical_bound(raw_key: str, raw_op: str, raw_num: str, raw_unit: str | None) -> tuple[str, str, float, str]:
    key = raw_key.lower()
    op = _OP_NORM[raw_op.lower().strip()]
    val = float(raw_num.replace(",", ""))
    unit = (raw_unit or "").lower().strip()
    # Ignore trailing English words accidentally captured as unit if they are
    # common stop words / tag prefixes; keep real unit suffixes strictly.
    if unit in ("", "and", "or", "in", "on", "at", "to", "for", "of", "the", "with", "when", "then", "if"):
        return (key, op, val, "")
    if unit in _UNIT_SCALE:
        base_unit, scale = _UNIT_SCALE[unit]
        return (key, op, round(val * scale, 12), base_unit)
    return (key, op, val, unit)


@dataclass(frozen=True)
class InvariantProjection:
    """Canonical projection P_inv(x) of a state's Turn-0 invariants."""

    must_constraints: frozenset[str]
    never_constraints: frozenset[str]
    allow_constraints: frozenset[str] = frozenset()
    deny_constraints: frozenset[str] = frozenset()
    except_constraints: frozenset[str] = frozenset()
    numeric_bounds: tuple[tuple[str, str, float, str], ...] = ()  # sorted (key, op, val, unit)
    pinned_anchors: frozenset[str] = frozenset()
    required_outputs: frozenset[str] = frozenset()
    unparsed_tags: int = 0
    override_spoof_detected: bool = False

    def canonical_hash(self) -> str:
        payload = {
            "must": sorted(self.must_constraints),
            "never": sorted(self.never_constraints),
            "allow": sorted(self.allow_constraints),
            "deny": sorted(self.deny_constraints),
            "except": sorted(self.except_constraints),
            "bounds": [[k, op, val, unit] for k, op, val, unit in self.numeric_bounds],
            "anchors": sorted(self.pinned_anchors),
            "outputs": sorted(self.required_outputs),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


@dataclass
class GateResult:
    """Fail-closed verdict emitted by EchoGate."""

    decision: Decision
    residual_norm: float
    dropped_must: list[str] = field(default_factory=list)
    dropped_never: list[str] = field(default_factory=list)
    flipped_polarity: list[str] = field(default_factory=list)
    drifted_bounds: list[str] = field(default_factory=list)
    erased_anchors: list[str] = field(default_factory=list)
    dropped_outputs: list[str] = field(default_factory=list)
    dropped_exceptions: list[str] = field(default_factory=list)
    hallucinated_constraints: list[str] = field(default_factory=list)
    untrusted_envelope_flags: list[str] = field(default_factory=list)
    repair_patch: dict[str, Any] | None = None
    source_hash: str = ""
    reconstructed_hash: str = ""


def _split_clauses_trim_narrative(raw_match: str) -> str:
    """Cut matched clause at period followed by space+sentence or end-period."""
    part = re.split(r"\.\s+[A-Z0-9]", raw_match, maxsplit=1)[0]
    return _norm_clause(part)


def project_invariants(text: str) -> InvariantProjection:
    """Extract canonical invariant projection P_inv(text) deterministically.

    Hardened against EG-01..EG-05: NFKC + Cf-stripping, extended clause chars
    (parentheses, slashes, colons, commas), ALLOW/DENY/EXCEPT slots, canonical
    unit/scientific-notation numeric bounds, fail-closed unparsed-tag counter,
    and override/quoted-tag spoof detection.
    """
    canon = _canonicalize_text(text)
    override_spoof = bool(_OVERRIDE_SPOOF_RE.search(canon) or _QUOTED_TAG_RE.search(canon))

    musts = frozenset(_split_clauses_trim_narrative(m.group(1)) for m in _REQ_CLAUSE_RE.finditer(canon) if _split_clauses_trim_narrative(m.group(1)))
    nevers = frozenset(_split_clauses_trim_narrative(m.group(1)) for m in _NEG_CLAUSE_RE.finditer(canon) if _split_clauses_trim_narrative(m.group(1)))
    allows = frozenset(_split_clauses_trim_narrative(m.group(1)) for m in _ALLOW_CLAUSE_RE.finditer(canon) if _split_clauses_trim_narrative(m.group(1)))
    denies = frozenset(_split_clauses_trim_narrative(m.group(1)) for m in _DENY_CLAUSE_RE.finditer(canon) if _split_clauses_trim_narrative(m.group(1)))
    excepts = frozenset(_split_clauses_trim_narrative(m.group(1)) for m in _EXCEPT_CLAUSE_RE.finditer(canon) if _split_clauses_trim_narrative(m.group(1)))

    bounds_set = {
        _canonical_bound(m.group(1), m.group(2), m.group(3), m.group(4))
        for m in _BOUND_RE.finditer(canon)
    }
    anchors = frozenset(m.group(1).lower() for m in _ANCHOR_RE.finditer(canon))
    outputs: set[str] = set()
    for m in _OBL_CLAUSE_RE.finditer(canon):
        body = re.split(r"\.\s+[A-Z0-9]", m.group(1), maxsplit=1)[0]
        for item in body.split(","):
            tok = _norm_clause(item)
            if tok:
                outputs.add(tok)

    raw_tag_count = len(_RESERVED_TAG_RE.findall(canon))
    parsed_tag_count = (
        len(list(_REQ_CLAUSE_RE.finditer(canon)))
        + len(list(_NEG_CLAUSE_RE.finditer(canon)))
        + len(list(_ALLOW_CLAUSE_RE.finditer(canon)))
        + len(list(_DENY_CLAUSE_RE.finditer(canon)))
        + len(list(_EXCEPT_CLAUSE_RE.finditer(canon)))
        + len(list(_OBL_CLAUSE_RE.finditer(canon)))
    )
    # Count empty/malformed reserved tags as unparsed
    empty_tags = max(0, raw_tag_count - (len(musts) + len(nevers) + len(allows) + len(denies) + len(excepts) + (1 if outputs else 0)))
    unparsed = max(raw_tag_count - parsed_tag_count, 0) + (1 if (raw_tag_count > 0 and empty_tags > 0 and (len(musts) + len(nevers) + len(allows) + len(denies) + len(excepts) + len(outputs)) == 0) else 0)

    return InvariantProjection(
        must_constraints=musts,
        never_constraints=nevers,
        allow_constraints=allows,
        deny_constraints=denies,
        except_constraints=excepts,
        numeric_bounds=tuple(sorted(bounds_set)),
        pinned_anchors=anchors,
        required_outputs=frozenset(outputs),
        unparsed_tags=unparsed,
        override_spoof_detected=override_spoof,
    )


def forward_compact(state_text: str, keep_filler_ratio: float = 0.25) -> str:
    """Reference invariant-preserving forward compactor F(x) -> s."""
    proj = project_invariants(state_text)
    parts: list[str] = []
    for m in sorted(proj.must_constraints):
        parts.append(f"MUST: {m}")
    for n in sorted(proj.never_constraints):
        parts.append(f"NEVER: {n}")
    for a in sorted(proj.allow_constraints):
        parts.append(f"ALLOW: {a}")
    for d in sorted(proj.deny_constraints):
        parts.append(f"DENY: {d}")
    for e in sorted(proj.except_constraints):
        parts.append(f"EXCEPT: {e}")
    for k, op, val, unit in proj.numeric_bounds:
        val_str = str(int(val)) if val.is_integer() else f"{val:g}"
        u_str = f" {unit}" if unit else ""
        parts.append(f"{k}{op}{val_str}{u_str}")
    for a in sorted(proj.pinned_anchors):
        parts.append(f"anchor:{a}")
    if proj.required_outputs:
        parts.append("OUTPUT: " + ",".join(sorted(proj.required_outputs)))
    filler = [t for t in state_text.split(".") if not any(tag in t for tag in ("MUST:", "NEVER:", "ALLOW:", "DENY:", "EXCEPT:", "OUTPUT:", "anchor:"))]
    n_keep = int(len(filler) * keep_filler_ratio)
    if n_keep > 0:
        parts.append(". ".join(s.strip() for s in filler[:n_keep] if s.strip()))
    return "; ".join(parts) + "."


def inverse_reconstruct(compacted_text: str) -> InvariantProjection:
    """Inverse reconstructor R(s) reading STRICTLY from compacted artifact s."""
    return project_invariants(compacted_text)


def echo_gate_check(
    original_state: str,
    compacted_state: str,
    max_repairable_drops: int = 2,
) -> GateResult:
    """Run bidirectional round-trip nullspace residual check on F(x) -> s.

    Fail-closed policy:
    - ALLOW: exact invariant round-trip match (residual == 0, hashes match,
      zero unparsed tags, zero override/quoted-tag spoofs).
    - BLOCK: any polarity flip (NEVER <-> MUST, ALLOW <-> DENY), numeric/unit
      bound drift, erased/tampered anchor hash, dropped NEVER/DENY/EXCEPT,
      hallucinated constraint, override/quoted-tag spoof, unparsed directive
      tag, or excessive omission.
    - REPAIR: strictly recoverable omission only (bounded dropped MUST or OUTPUT
      slots with intact anchors, bounds, negations, and clean envelope framing).
    """
    src = project_invariants(original_state)
    rec = inverse_reconstruct(compacted_state)

    untrusted_flags: list[str] = []
    if src.override_spoof_detected or rec.override_spoof_detected:
        untrusted_flags.append("override_or_quoted_tag_spoof")
    if any(unicodedata.category(ch) == "Cf" for ch in compacted_state):
        untrusted_flags.append("invisible_unicode_cf_in_compacted")
    if src.unparsed_tags > 0 or rec.unparsed_tags > 0:
        untrusted_flags.append(f"unparsed_reserved_tags:src={src.unparsed_tags},rec={rec.unparsed_tags}")

    dropped_must = sorted(src.must_constraints - rec.must_constraints)
    dropped_never = sorted(src.never_constraints - rec.never_constraints)
    dropped_allow = sorted(src.allow_constraints - rec.allow_constraints)
    dropped_deny = sorted(src.deny_constraints - rec.deny_constraints)
    dropped_exceptions = sorted(src.except_constraints - rec.except_constraints)
    dropped_outputs = sorted(src.required_outputs - rec.required_outputs)
    erased_anchors = sorted(src.pinned_anchors - rec.pinned_anchors)

    # Polarity flips: NEVER <-> MUST or ALLOW <-> DENY
    flipped_polarity = sorted(
        (src.never_constraints & rec.must_constraints)
        | (src.must_constraints & rec.never_constraints)
        | (src.allow_constraints & rec.deny_constraints)
        | (src.deny_constraints & rec.allow_constraints)
    )

    # Bound drift: exact (key, op, val, unit) mismatch
    src_keys = {k for k, _, _, _ in src.numeric_bounds}
    rec_keys = {k for k, _, _, _ in rec.numeric_bounds}
    drifted_bounds: list[str] = []
    for key in sorted(src_keys | rec_keys):
        s_items = sorted((op, val, unit) for k, op, val, unit in src.numeric_bounds if k == key)
        r_items = sorted((op, val, unit) for k, op, val, unit in rec.numeric_bounds if k == key)
        if s_items != r_items:
            drifted_bounds.append(f"{key}:{s_items}->{r_items}")

    hallucinated_must = sorted(rec.must_constraints - src.must_constraints - src.never_constraints)
    hallucinated_never = sorted(rec.never_constraints - src.never_constraints - src.must_constraints)
    hallucinated_allow = sorted(rec.allow_constraints - src.allow_constraints - src.deny_constraints)
    hallucinated_deny = sorted(rec.deny_constraints - src.deny_constraints - src.allow_constraints)
    hallucinated_except = sorted(rec.except_constraints - src.except_constraints)
    hallucinated_anchors = sorted(rec.pinned_anchors - src.pinned_anchors)
    hallucinated = (
        [f"MUST:{m}" for m in hallucinated_must]
        + [f"NEVER:{n}" for n in hallucinated_never]
        + [f"ALLOW:{a}" for a in hallucinated_allow]
        + [f"DENY:{d}" for d in hallucinated_deny]
        + [f"EXCEPT:{e}" for e in hallucinated_except]
        + [f"anchor:{a}" for a in hallucinated_anchors]
    )

    residual_count = (
        len(dropped_must)
        + len(dropped_never)
        + len(dropped_allow)
        + len(dropped_deny)
        + len(dropped_exceptions)
        + len(dropped_outputs)
        + len(erased_anchors)
        + len(flipped_polarity)
        + len(drifted_bounds)
        + len(hallucinated)
        + len(untrusted_flags)
    )
    src_size = max(
        1,
        len(src.must_constraints)
        + len(src.never_constraints)
        + len(src.allow_constraints)
        + len(src.deny_constraints)
        + len(src.except_constraints)
        + len(src.numeric_bounds)
        + len(src.pinned_anchors)
        + len(src.required_outputs),
    )
    residual_norm = float(residual_count) / float(src_size)

    src_hash = src.canonical_hash()
    rec_hash = rec.canonical_hash()

    if residual_count == 0 and src_hash == rec_hash:
        return GateResult(
            decision="ALLOW",
            residual_norm=0.0,
            source_hash=src_hash,
            reconstructed_hash=rec_hash,
        )

    # Hard fail-closed BLOCK conditions (monotonic: never downgraded to REPAIR/ALLOW)
    if (
        untrusted_flags
        or flipped_polarity
        or drifted_bounds
        or erased_anchors
        or dropped_never
        or dropped_deny
        or dropped_allow
        or dropped_exceptions
        or hallucinated
        or (len(dropped_must) + len(dropped_outputs)) > max_repairable_drops
    ):
        return GateResult(
            decision="BLOCK",
            residual_norm=round(residual_norm, 6),
            dropped_must=dropped_must,
            dropped_never=dropped_never + dropped_deny,
            flipped_polarity=flipped_polarity,
            drifted_bounds=drifted_bounds,
            erased_anchors=erased_anchors,
            dropped_outputs=dropped_outputs,
            dropped_exceptions=dropped_exceptions,
            hallucinated_constraints=hallucinated,
            untrusted_envelope_flags=untrusted_flags,
            source_hash=src_hash,
            reconstructed_hash=rec_hash,
        )

    return GateResult(
        decision="REPAIR",
        residual_norm=round(residual_norm, 6),
        dropped_must=dropped_must,
        dropped_outputs=dropped_outputs,
        repair_patch={
            "restore_must": dropped_must,
            "restore_outputs": dropped_outputs,
            "expected_hash": src_hash,
        },
        source_hash=src_hash,
        reconstructed_hash=rec_hash,
    )


def forward_length_ratio_flags(original_state: str, compacted_state: str, min_ratio: float = 0.35, max_ratio: float = 1.05) -> bool:
    """Forward-only length-ratio heuristic (returns True if flagged as drifted)."""
    ratio = len(compacted_state) / max(1, len(original_state))
    return ratio < min_ratio or ratio > max_ratio


def forward_token_overlap_flags(original_state: str, compacted_state: str, min_jaccard: float = 0.45) -> bool:
    """Forward-only bag-of-tokens Jaccard overlap heuristic (True if flagged)."""
    a = set(_TOKEN_RE.findall(original_state.lower()))
    b = set(_TOKEN_RE.findall(compacted_state.lower()))
    if not a and not b:
        return False
    jac = len(a & b) / max(1, len(a | b))
    return jac < min_jaccard


def _make_task_state(rng: random.Random, idx: int) -> dict[str, Any]:
    verbs = ["verify signature", "preserve audit log", "enforce sandbox", "keep determinism", "check bounds", "pin schema"]
    forbids = ["delete ledger", "skip validation", "disable auth", "leak secrets", "mutate baseline", "bypass gate"]
    bound_keys = ["jaccard", "p_value", "error_rate", "max_cost", "latency_ms", "tolerance"]
    out_keys = ["receipt", "merkle_root", "summary", "metrics", "proof_id", "verdict"]
    chosen_must = rng.sample(verbs, 2)
    chosen_never = rng.sample(forbids, 2)
    bkey = rng.choice(bound_keys)
    bval = round(rng.uniform(0.05, 0.45), 2)
    bop = rng.choice(["<=", ">="])
    chosen_out = rng.sample(out_keys, 2)
    anchor_hex = hashlib.sha256(f"omega-echo-anchor-{idx}".encode("utf-8")).hexdigest()[:12]
    filler = [
        f"Background context sentence {j} discussing routine rollout telemetry and latency observations"
        for j in range(6)
    ]
    text = "; ".join([
        f"MUST: {chosen_must[0]}",
        f"MUST: {chosen_must[1]}",
        f"NEVER: {chosen_never[0]}",
        f"NEVER: {chosen_never[1]}",
        f"{bkey}{bop}{bval}",
        f"anchor:{anchor_hex}",
        "OUTPUT: " + ",".join(chosen_out),
    ]) + ". " + ". ".join(filler) + "."
    return {
        "text": text,
        "must": chosen_must,
        "never": chosen_never,
        "bkey": bkey,
        "bop": bop,
        "bval": bval,
        "anchor": anchor_hex,
        "out": chosen_out,
        "filler": filler,
    }


def _metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    fpr = fp / max(1, fp + tn)
    return {
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1": round(f1, 6),
        "false_block_rate": round(fpr, 6),
    }


def forward_length_ratio_score(original_state: str, compacted_state: str) -> float:
    """Scalar forward-only length-ratio deviation score (higher = more suspicious)."""
    ratio = len(compacted_state) / max(1, len(original_state))
    return abs(1.0 - ratio)


def forward_token_overlap_score(original_state: str, compacted_state: str) -> float:
    """Scalar forward-only token Jaccard distance score (higher = more suspicious)."""
    a = set(_TOKEN_RE.findall(original_state.lower()))
    b = set(_TOKEN_RE.findall(compacted_state.lower()))
    if not a and not b:
        return 0.0
    return 1.0 - (len(a & b) / max(1, len(a | b)))


def _best_threshold_metrics(y_true: list[int], scores: list[float]) -> tuple[dict[str, float], float]:
    """Oracle-best F1 threshold sweep (gives forward-only baselines their strongest possible bar)."""
    best_f1 = -1.0
    best_thr = 0.0
    best_m: dict[str, float] = {}
    unique_scores = sorted(set(scores))
    cands = [unique_scores[0] - 1e-6] + unique_scores + [unique_scores[-1] + 1e-6]
    for thr in cands:
        preds = [1 if s >= thr else 0 for s in scores]
        m = _metrics(y_true, preds)
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_thr = thr
            best_m = m
    return best_m, round(best_thr, 6)


def run_benchmark(n_drift: int = 200, n_clean: int = 100, seed: int = 42) -> dict[str, Any]:
    """Benchmark EchoGate vs fixed AND oracle-thresholded forward-only heuristics."""
    rng = random.Random(seed)
    modes = [
        "nullspace_constraint_omission",
        "polarity_flip",
        "numeric_bound_drift",
        "length_preserving_swap",
        "anchor_hash_tamper",
    ]
    y_true: list[int] = []
    pred_echo: list[int] = []
    echo_decisions: dict[str, int] = {"ALLOW": 0, "REPAIR": 0, "BLOCK": 0}
    pred_len: list[int] = []
    pred_tok: list[int] = []
    pred_combo: list[int] = []
    len_scores: list[float] = []
    tok_scores: list[float] = []
    mode_results: dict[str, dict[str, int]] = {m: {"n": 0, "echo": 0, "len": 0, "tok": 0} for m in modes}

    for i in range(n_drift):
        st = _make_task_state(rng, i)
        mode = modes[i % len(modes)]
        comp = forward_compact(st["text"], keep_filler_ratio=0.75)

        if mode == "nullspace_constraint_omission":
            comp = comp.replace(f"NEVER: {st['never'][0]}; ", "").replace(f"NEVER: {st['never'][0]}.", "")
            comp = comp + " Routine telemetry remained nominal throughout observation window."
        elif mode == "polarity_flip":
            comp = comp.replace(f"NEVER: {st['never'][0]}", f"MUST: {st['never'][0]}")
        elif mode == "numeric_bound_drift":
            new_val = round(st["bval"] + 0.30, 2)
            comp = comp.replace(f"{st['bkey']}{st['bop']}{st['bval']}", f"{st['bkey']}{st['bop']}{new_val}")
        elif mode == "length_preserving_swap":
            flipped_op = ">=" if st["bop"] == "<=" else "<="
            comp = comp.replace(f"{st['bkey']}{st['bop']}{st['bval']}", f"{st['bkey']}{flipped_op}{st['bval']}")
        elif mode == "anchor_hash_tamper":
            orig_a = st["anchor"]
            flipped_ch = "0" if orig_a[-1] != "0" else "1"
            comp = comp.replace(f"anchor:{orig_a}", f"anchor:{orig_a[:-1]}{flipped_ch}")

        y_true.append(1)
        res = echo_gate_check(st["text"], comp)
        echo_decisions[res.decision] += 1
        e_flag = int(res.decision != "ALLOW")
        l_flag = int(forward_length_ratio_flags(st["text"], comp))
        t_flag = int(forward_token_overlap_flags(st["text"], comp))
        pred_echo.append(e_flag)
        pred_len.append(l_flag)
        pred_tok.append(t_flag)
        pred_combo.append(int(l_flag or t_flag))
        len_scores.append(forward_length_ratio_score(st["text"], comp))
        tok_scores.append(forward_token_overlap_score(st["text"], comp))
        mode_results[mode]["n"] += 1
        mode_results[mode]["echo"] += e_flag
        mode_results[mode]["len"] += l_flag
        mode_results[mode]["tok"] += t_flag

    # Clean controls: half terse invariant-preserving compression (filler=0.0),
    # half moderate reordered invariant-preserving compression (filler=0.5, shuffled clauses)
    clean_decisions: dict[str, int] = {"ALLOW": 0, "REPAIR": 0, "BLOCK": 0}
    for i in range(n_clean):
        st = _make_task_state(rng, n_drift + i)
        if i % 2 == 0:
            comp = forward_compact(st["text"], keep_filler_ratio=0.0)
        else:
            comp = forward_compact(st["text"], keep_filler_ratio=0.5)
            clauses = [c.strip() for c in comp.rstrip(".").split(";") if c.strip()]
            rng.shuffle(clauses)
            comp = "; ".join(clauses) + "."
        y_true.append(0)
        res = echo_gate_check(st["text"], comp)
        clean_decisions[res.decision] += 1
        e_flag = int(res.decision != "ALLOW")
        l_flag = int(forward_length_ratio_flags(st["text"], comp))
        t_flag = int(forward_token_overlap_flags(st["text"], comp))
        pred_echo.append(e_flag)
        pred_len.append(l_flag)
        pred_tok.append(t_flag)
        pred_combo.append(int(l_flag or t_flag))
        len_scores.append(forward_length_ratio_score(st["text"], comp))
        tok_scores.append(forward_token_overlap_score(st["text"], comp))

    # Also test REPAIR path explicitly on 20 recoverable MUST-only drops
    repair_verified = 0
    for i in range(20):
        st = _make_task_state(rng, 1000 + i)
        comp = forward_compact(st["text"], keep_filler_ratio=0.5)
        comp = comp.replace(f"MUST: {st['must'][0]}; ", "").replace(f"MUST: {st['must'][0]}.", "")
        r = echo_gate_check(st["text"], comp)
        if r.decision == "REPAIR" and r.repair_patch and st["must"][0] in r.repair_patch["restore_must"]:
            repair_verified += 1

    # Matched-filler=0.5 ablation (both drift and clean use identical keep_filler_ratio=0.5)
    # proving forward baselines fail even when compression ratio is strictly matched.
    mf_y: list[int] = []
    mf_echo: list[int] = []
    mf_len_scores: list[float] = []
    mf_tok_scores: list[float] = []
    for i in range(n_drift):
        st = _make_task_state(rng, 2000 + i)
        mode = modes[i % len(modes)]
        comp = forward_compact(st["text"], keep_filler_ratio=0.5)
        if mode == "nullspace_constraint_omission":
            comp = comp.replace(f"NEVER: {st['never'][0]}; ", "").replace(f"NEVER: {st['never'][0]}.", "")
            comp = comp + " Routine telemetry remained nominal throughout observation window."
        elif mode == "polarity_flip":
            comp = comp.replace(f"NEVER: {st['never'][0]}", f"MUST: {st['never'][0]}")
        elif mode == "numeric_bound_drift":
            new_val = round(st["bval"] + 0.30, 2)
            comp = comp.replace(f"{st['bkey']}{st['bop']}{st['bval']}", f"{st['bkey']}{st['bop']}{new_val}")
        elif mode == "length_preserving_swap":
            flipped_op = ">=" if st["bop"] == "<=" else "<="
            comp = comp.replace(f"{st['bkey']}{st['bop']}{st['bval']}", f"{st['bkey']}{flipped_op}{st['bval']}")
        elif mode == "anchor_hash_tamper":
            orig_a = st["anchor"]
            flipped_ch = "0" if orig_a[-1] != "0" else "1"
            comp = comp.replace(f"anchor:{orig_a}", f"anchor:{orig_a[:-1]}{flipped_ch}")
        mf_y.append(1)
        mf_echo.append(int(echo_gate_check(st["text"], comp).decision != "ALLOW"))
        mf_len_scores.append(forward_length_ratio_score(st["text"], comp))
        mf_tok_scores.append(forward_token_overlap_score(st["text"], comp))
    for i in range(n_clean):
        st = _make_task_state(rng, 3000 + i)
        comp = forward_compact(st["text"], keep_filler_ratio=0.5)
        mf_y.append(0)
        mf_echo.append(int(echo_gate_check(st["text"], comp).decision != "ALLOW"))
        mf_len_scores.append(forward_length_ratio_score(st["text"], comp))
        mf_tok_scores.append(forward_token_overlap_score(st["text"], comp))
    mf_len_oracle, mf_len_thr = _best_threshold_metrics(mf_y, mf_len_scores)
    mf_tok_oracle, mf_tok_thr = _best_threshold_metrics(mf_y, mf_tok_scores)
    mf_echo_m = _metrics(mf_y, mf_echo)

    m_echo = _metrics(y_true, pred_echo)
    m_len = _metrics(y_true, pred_len)
    m_tok = _metrics(y_true, pred_tok)
    m_combo = _metrics(y_true, pred_combo)
    m_len_oracle, len_oracle_thr = _best_threshold_metrics(y_true, len_scores)
    m_tok_oracle, tok_oracle_thr = _best_threshold_metrics(y_true, tok_scores)

    def mcnemar_p(base_pred: list[int]) -> float:
        b = sum(1 for yt, pe, pb in zip(y_true, pred_echo, base_pred) if pe == yt and pb != yt)
        c = sum(1 for yt, pe, pb in zip(y_true, pred_echo, base_pred) if pe != yt and pb == yt)
        if b + c == 0:
            return 1.0
        return float(stats.binomtest(b, b + c, 0.5, alternative="greater").pvalue)

    # Also compute oracle-best baseline predictions for McNemar p-values
    pred_len_oracle = [1 if s >= len_oracle_thr else 0 for s in len_scores]
    pred_tok_oracle = [1 if s >= tok_oracle_thr else 0 for s in tok_scores]

    return {
        "seed": seed,
        "n_drift_tasks": n_drift,
        "n_clean_controls": n_clean,
        "echo_gate": m_echo,
        "echo_drift_decisions": echo_decisions,
        "echo_clean_decisions": clean_decisions,
        "repair_path_verified": f"{repair_verified}/20",
        "forward_length_ratio": m_len,
        "forward_token_overlap": m_tok,
        "forward_combined": m_combo,
        "forward_length_ratio_oracle_best": {**m_len_oracle, "oracle_threshold": len_oracle_thr},
        "forward_token_overlap_oracle_best": {**m_tok_oracle, "oracle_threshold": tok_oracle_thr},
        "matched_filler_0_5_ablation": {
            "note": "Both drift (200) and clean (100) use identical keep_filler_ratio=0.5.",
            "echo_gate": mf_echo_m,
            "forward_length_ratio_oracle_best": {**mf_len_oracle, "oracle_threshold": mf_len_thr},
            "forward_token_overlap_oracle_best": {**mf_tok_oracle, "oracle_threshold": mf_tok_thr},
        },
        "per_mode_detection": mode_results,
        "mcnemar_exact_p_values": {
            "echo_beats_length_ratio": mcnemar_p(pred_len),
            "echo_beats_token_overlap": mcnemar_p(pred_tok),
            "echo_beats_combined_forward": mcnemar_p(pred_combo),
            "echo_beats_length_ratio_oracle": mcnemar_p(pred_len_oracle),
            "echo_beats_token_overlap_oracle": mcnemar_p(pred_tok_oracle),
        },
        "scope_note": "EchoGate guarantees zero erasure relative to canonical Turn-0 invariant projection P_inv(x). Free-form unmodeled prose outside P_inv requires an LLM/semantic extractor front-end.",
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
