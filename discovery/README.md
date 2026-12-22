# ResearchGravity Omega Discovery Compiler (`discovery/`)

Modular Python 3.10+ package for cross-silo Swanson bridge discovery, formal falsification with Z3/SymPy/NumPy, and zero-dependency Ed25519 + RFC 6962 Merkle receipt sealing. Grounded in the Exteriority Principle: an observer trapped inside a closed system cannot step outside that system to verify its boundaries, rules, or collapse modes, so verification relies on exogenous cross-silo inputs, independent formal solvers, real data, and offline cryptographic proofs.

## Modules

- `discovery/crypto_seal.py`: Pure-stdlib RFC 8032 Ed25519 signing/verification, RFC 8785-aligned JCS canonical JSON, domain-separated `0x00` leaf / `0x01` internal SHA-256 Merkle root with odd-leaf duplication (matching Meta-Vengine `mlock.crypto.merkle_root`, distinct from RFC 6962 Section 2.1 split-at-largest-power-of-two recursion), and reserved `ML-DSA-65` metadata slots (metadata only; no ML-DSA signing math).
- `discovery/silo_harvester.py`: Strict read-only SQLite URI reader for `antigravity.db`, direct NumPy float32 reader for `vec_findings_vector_chunks00` (no sqlite-vec extension required), and rate-limited HTTPS client for `export.arxiv.org`.
- `discovery/swanson_matrix.py`: Eight domain-exclusive silos, structural operator extractor `(State X, Invariant I, Collapse Mode P, Stabilizer U)`, and strict 4-way zero-overlap Swanson bridge miner (`0` shared authors, `0` shared sessions, `0` existing lineage edges, `lexical_jaccard <= 0.14`).
- `discovery/falsifier_lab.py`: Gates `F1..F5` backed by Z3, SymPy, and NumPy with fail-closed verdicts: `PROVED_INVENTION`, `MUTATED_SURVIVOR`, `CONDITIONAL_NEEDS_DISCRIMINATOR`, `FALSIFIED_NEGATIVE_SPACE`.
- `discovery/inventions/`: Integrated verified invention modules (`fiblock.py`, `orthocascade.py`, `echogate.py`, `wilsongate.py`, `desitter_search.py`), Z3/SymPy proof runners (`formal_proofs.py`, `wilsongate_proofs.py`, `desitter_proofs.py`), and zero-`sorry` Lean 4 companion specs (`OmegaInventions.lean`, `DeSitterSearch.lean`). Note: `lean` is not installed locally in this environment; live proof checking runs via Z3 and SymPy.
- `discovery/compiler.py`: End-to-end orchestrator producing signed or unsigned `omega_receipt.json` artifacts.
- `discovery/cli.py`: Command-line interface for `python3 -m discovery`.

## CLI Quickstart

```bash
# Harvest local read-only corpus, mine zero-overlap bridges, and emit signed receipt
python3 -m discovery invent \
  --invariant "bounded online cache stability under bursty drift" \
  --db ~/.agent-core/storage/antigravity.db \
  --vec-db ~/.agent-core/storage/antigravity_vec.db \
  --sign \
  --out ./out

# Include live rate-limited export.arxiv.org 8-silo query
python3 -m discovery invent \
  --invariant "correlated blind-spot damping" \
  --live-arxiv \
  --sign \
  --out ./out

# Offline Ed25519 + RFC 6962 Merkle + JCS verification (exit 0 valid, exit 1 tampered)
python3 -m discovery verify ./out/omega_receipt.json

# Run Z3 + SymPy formal proofs for integrated Omega inventions
python3 -m discovery prove-inventions
```

## Guarantees

- Local SQLite databases are opened strictly with `mode=ro` URI semantics.
- Vector chunk decoding uses NumPy directly against `vec_findings_vector_chunks00` without loading `vec0`.
- Free-text subjects without explicit theorem obligations never receive `PROVED_INVENTION`; they fail closed as `CONDITIONAL_NEEDS_DISCRIMINATOR`.
- Any 1-byte tamper to a signed receipt body, Merkle leaf/root, or Ed25519 envelope fails offline verification with exit code `1`.
