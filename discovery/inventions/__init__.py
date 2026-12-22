"""Verified Omega Run #1 invention modules and formal proof suites.

Includes:
- fiblock: Aperiodic multi-scale retention & two-tier anchor/hot slab paging (v3)
- orthocascade: Spectral eRank + Marchenko-Pastur verifier cascade
- echogate: Bidirectional round-trip nullspace residual gate
- wilsongate: Non-Abelian lattice gauge holonomy & sheaf-curvature verifier
- desitter_search: Two-tiered metastable discovery optimizer with Casimir pressure
- formal_proofs / wilsongate_proofs / desitter_proofs: Z3 + SymPy proof runners
"""

from __future__ import annotations

from discovery.inventions import (
    desitter_proofs,
    desitter_search,
    echogate,
    fiblock,
    formal_proofs,
    orthocascade,
    wilsongate,
    wilsongate_proofs,
)

__all__ = [
    "desitter_proofs",
    "desitter_search",
    "echogate",
    "fiblock",
    "formal_proofs",
    "orthocascade",
    "wilsongate",
    "wilsongate_proofs",
]
