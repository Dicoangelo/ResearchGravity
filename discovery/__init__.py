"""ResearchGravity Omega Discovery Compiler package.

Provides zero-dependency cryptographic sealing (RFC 8032 Ed25519, RFC 8785 JCS,
0x00/0x01 SHA-256 Merkle with odd-leaf duplication), read-only local SQLite and
raw float32 vector chunk harvesting, live arXiv silo querying, strict 4-way
Swanson zero-overlap bridge mining, and Z3/SymPy/NumPy formal falsification gates.
"""

from __future__ import annotations

from discovery.compiler import compile_discovery, run_prove_inventions
from discovery.crypto_seal import (
    ED25519_ALG,
    PQC_RESERVED_ALG,
    build_crypto_envelope,
    canonicalize_jcs,
    ed25519_public_from_seed,
    ed25519_sign,
    ed25519_verify,
    generate_ed25519_keypair,
    merkle_root,
    seal_receipt,
    sha256_bytes,
    sha256_canonical,
    verify_crypto_envelope,
    verify_receipt,
    verify_receipt_file,
)
from discovery.falsifier_lab import (
    EpistemicVerdict,
    FalsificationReport,
    GateResult,
    TheoremSpec,
    run_theorem_spec,
)
from discovery.silo_harvester import (
    FindingRecord,
    HarvestResult,
    LineageEdge,
    PaperRecord,
    VectorMatrix,
    fetch_arxiv_silo,
    harvest_arxiv_silos,
    harvest_local_db,
    load_findings_vec_matrix,
)
from discovery.swanson_matrix import (
    DEFAULT_SILOS,
    OperatorSignature,
    SiloNode,
    SwansonBridge,
    classify_silo,
    extract_operator_signature,
    lexical_jaccard,
    mine_swanson_bridges,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_SILOS",
    "ED25519_ALG",
    "EpistemicVerdict",
    "FalsificationReport",
    "FindingRecord",
    "GateResult",
    "HarvestResult",
    "LineageEdge",
    "OperatorSignature",
    "PQC_RESERVED_ALG",
    "PaperRecord",
    "SiloNode",
    "SwansonBridge",
    "TheoremSpec",
    "VectorMatrix",
    "__version__",
    "build_crypto_envelope",
    "canonicalize_jcs",
    "classify_silo",
    "compile_discovery",
    "ed25519_public_from_seed",
    "ed25519_sign",
    "ed25519_verify",
    "extract_operator_signature",
    "fetch_arxiv_silo",
    "generate_ed25519_keypair",
    "harvest_arxiv_silos",
    "harvest_local_db",
    "lexical_jaccard",
    "load_findings_vec_matrix",
    "merkle_root",
    "mine_swanson_bridges",
    "run_prove_inventions",
    "run_theorem_spec",
    "seal_receipt",
    "sha256_bytes",
    "sha256_canonical",
    "verify_crypto_envelope",
    "verify_receipt",
    "verify_receipt_file",
]
