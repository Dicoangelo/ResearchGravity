"""End-to-end Omega discovery compiler orchestrating harvest, Swanson mining, proofs, and sealing."""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp
import z3

from discovery.crypto_seal import (
    RECEIPT_SCHEMA_VERSION,
    SCOPE_NOTE,
    build_crypto_envelope,
    compute_merkle_leaves,
    merkle_root,
    seal_receipt,
)
from discovery.falsifier_lab import run_structural_smoke_report
from discovery.silo_harvester import (
    DEFAULT_DB_PATH,
    FindingRecord,
    LineageEdge,
    PaperRecord,
    harvest_arxiv_silos,
    harvest_local_db,
)
from discovery.swanson_matrix import build_nodes, mine_swanson_bridges


def compile_discovery(
    invariant: str,
    *,
    db_path: str | Path | None = None,
    vec_db_path: str | Path | None = None,
    live_arxiv: bool = False,
    sign: bool = False,
    out_dir: str | Path | None = None,
    limit_findings: int | None = 500,
    max_jaccard: float = 0.14,
    top_k_bridges: int = 25,
    max_arxiv_per_silo: int = 4,
    seed32: bytes | None = None,
) -> dict[str, Any]:
    """Run the Omega discovery pipeline and return the compiled receipt payload."""
    findings: list[FindingRecord] = []
    papers: list[PaperRecord] = []
    lineage_edges: list[LineageEdge] = []
    vectors = None
    sources: dict[str, Any] = {
        "local_db": None,
        "vec_db": None,
        "arxiv_silos": [],
    }

    target_db = Path(db_path).expanduser() if db_path is not None else None
    if target_db is None and DEFAULT_DB_PATH.is_file():
        target_db = DEFAULT_DB_PATH

    if target_db is not None:
        harvest = harvest_local_db(
            target_db,
            vec_db_path=vec_db_path,
            active_only=True,
            limit_findings=limit_findings,
        )
        findings.extend(harvest.findings)
        papers.extend(harvest.papers)
        lineage_edges.extend(harvest.lineage_edges)
        vectors = harvest.vectors
        sources["local_db"] = harvest.source_db
        sources["vec_db"] = harvest.source_vec_db

    if live_arxiv:
        arxiv_papers, fetched_silos = harvest_arxiv_silos(
            max_per_silo=max_arxiv_per_silo,
            subject_filter=invariant,
        )
        papers.extend(arxiv_papers)
        sources["arxiv_silos"] = fetched_silos

    nodes = build_nodes(findings=findings, papers=papers)
    bridges = mine_swanson_bridges(
        nodes,
        lineage_edges,
        max_jaccard=max_jaccard,
        top_k=top_k_bridges,
        vectors=vectors,
    )
    falsification = run_structural_smoke_report(invariant, len(bridges))

    silo_counts: dict[str, int] = {}
    for node in nodes:
        silo_counts[node.silo] = silo_counts.get(node.silo, 0) + 1

    payload: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "invariant_target": invariant,
        "toolchain": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sympy": sp.__version__,
            "z3": z3.get_version_string(),
        },
        "corpus_meta": {
            "sources": sources,
            "findings_loaded": len(findings),
            "papers_loaded": len(papers),
            "lineage_edges_loaded": len(lineage_edges),
            "vectors_loaded": len(vectors.finding_ids) if vectors is not None else 0,
            "classified_nodes": len(nodes),
            "silo_counts": dict(sorted(silo_counts.items())),
        },
        "formal_gates": falsification.to_dict(),
        "swanson_gate": {
            "max_jaccard": max_jaccard,
            "shared_authors_required": 0,
            "shared_sessions_required": 0,
            "lineage_edges_required": 0,
            "bridge_count": len(bridges),
        },
        "bridges": [b.to_dict() for b in bridges],
        "inventions": [],
        "epistemic_verdict": falsification.verdict.value,
        "scope_note": SCOPE_NOTE,
    }

    if sign:
        receipt = seal_receipt(payload, seed32=seed32)
    else:
        leaves = compute_merkle_leaves(payload)
        receipt = dict(payload)
        receipt["merkle_leaves"] = leaves
        receipt["merkle_root"] = merkle_root(leaves)

    if out_dir is not None:
        out_path = Path(out_dir).expanduser().resolve()
        out_path.mkdir(parents=True, exist_ok=True)
        receipt_file = out_path / "omega_receipt.json"
        receipt_file.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return {"receipt": receipt, "receipt_path": str(receipt_file)}

    return {"receipt": receipt, "receipt_path": None}


def run_prove_inventions() -> dict[str, Any]:
    """Execute Z3/SymPy formal proofs for all 5 integrated Omega inventions."""
    from discovery.inventions import desitter_proofs, formal_proofs, wilsongate_proofs

    core_results = formal_proofs.run_all_proofs()
    core_ok = bool(core_results["summary"]["all_passed"])

    wilson_results = wilsongate_proofs.run_all_proofs()
    wilson_ok = bool(wilson_results["all_passed"])

    desitter_results = desitter_proofs.run_all_proofs()
    desitter_ok = bool(desitter_results["summary"]["all_proved"])

    all_ok = core_ok and wilson_ok and desitter_ok
    return {
        "all_passed": all_ok,
        "suites": {
            "core_inventions": {"passed": core_ok, "summary": core_results["summary"]},
            "wilsongate": {
                "passed": wilson_ok,
                "summary": {
                    "proof_count": wilson_results["proof_count"],
                    "all_passed": wilson_ok,
                },
            },
            "desitter_search": {"passed": desitter_ok, "summary": desitter_results["summary"]},
        },
        "results": {
            "core_inventions": core_results,
            "wilsongate": wilson_results,
            "desitter_search": desitter_results,
        },
    }


__all__ = [
    "build_crypto_envelope",
    "compile_discovery",
    "run_prove_inventions",
]
