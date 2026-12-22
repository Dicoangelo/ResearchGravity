"""CLI entry point for the ResearchGravity Omega discovery compiler."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from discovery.compiler import compile_discovery, run_prove_inventions
from discovery.crypto_seal import verify_receipt_file


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m discovery",
        description="ResearchGravity Omega Discovery Compiler",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_invent = sub.add_parser("invent", help="Compile cross-silo Swanson bridges for an invariant")
    p_invent.add_argument("--invariant", required=True, help="Invariant subject or target thesis")
    p_invent.add_argument("--db", dest="db_path", default=None, help="Path to read-only antigravity.db")
    p_invent.add_argument(
        "--vec-db", dest="vec_db_path", default=None, help="Path to read-only antigravity_vec.db"
    )
    p_invent.add_argument(
        "--live-arxiv", action="store_true", help="Also query live export.arxiv.org 8-silo feeds"
    )
    p_invent.add_argument(
        "--sign", action="store_true", help="Seal receipt with RFC 8032 Ed25519 + RFC 6962 Merkle"
    )
    p_invent.add_argument("--out", dest="out_dir", default=None, help="Output directory for omega_receipt.json")
    p_invent.add_argument("--limit-findings", type=int, default=500, help="Max local findings to scan")
    p_invent.add_argument("--max-jaccard", type=float, default=0.14, help="Strict lexical Jaccard cap")
    p_invent.add_argument("--top-k", type=int, default=25, help="Max Swanson bridges emitted")

    p_verify = sub.add_parser("verify", help="Offline Ed25519 + Merkle + JCS receipt verification")
    p_verify.add_argument("receipt", help="Path to omega_receipt.json")
    p_verify.add_argument(
        "--pub-key", dest="pub_key", default=None, help="Optional pinned Ed25519 public key (base64)"
    )

    sub.add_parser("prove-inventions", help="Run Z3/SymPy formal proofs for integrated inventions")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "invent":
        outcome = compile_discovery(
            args.invariant,
            db_path=args.db_path,
            vec_db_path=args.vec_db_path,
            live_arxiv=args.live_arxiv,
            sign=args.sign,
            out_dir=args.out_dir,
            limit_findings=args.limit_findings,
            max_jaccard=args.max_jaccard,
            top_k_bridges=args.top_k,
        )
        receipt = outcome["receipt"]
        summary = {
            "epistemic_verdict": receipt["epistemic_verdict"],
            "bridge_count": receipt["swanson_gate"]["bridge_count"],
            "merkle_root": receipt["merkle_root"],
            "signed": "crypto_envelope" in receipt,
            "receipt_path": outcome["receipt_path"],
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "verify":
        ok, reasons = verify_receipt_file(args.receipt, pinned_pub_b64=args.pub_key)
        if ok:
            print(json.dumps({"valid": True, "receipt": args.receipt}))
            return 0
        print(json.dumps({"valid": False, "receipt": args.receipt, "reasons": reasons}), file=sys.stderr)
        return 1

    if args.command == "prove-inventions":
        outcome = run_prove_inventions()
        print(json.dumps(outcome, indent=2))
        return 0 if outcome["all_passed"] else 1

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
