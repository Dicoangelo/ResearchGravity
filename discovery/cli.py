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
    sub.add_parser("aion-prove", help="Run all 4 AION/Dream Z3+SymPy proof suites (121 checks)")

    p_demo = sub.add_parser("aion-demo", help="Run fast deterministic coupled 5-arm AION demo")
    p_demo.add_argument("--trials", type=int, default=10, help="Trials per arm (default: 10)")
    p_demo.add_argument("--generations", type=int, default=8, help="Generations per trial (default: 8)")
    p_demo.add_argument("--compaction-p", type=float, default=0.35, help="Burst compaction rate (default: 0.35)")
    p_demo.add_argument("--lambda-ext", type=float, default=2.0, help="Exterior reaction branching rate")
    p_demo.add_argument("--seed", type=int, default=20261222, help="Deterministic RNG seed")

    p_shield = sub.add_parser(
        "aion-shield",
        help="Self-healing context compaction CLI (demo|seal|recover|audit|verify)",
    )
    p_shield.add_argument(
        "shield_args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to discovery.aion.aion_shield",
    )

    p_prove_all = sub.add_parser(
        "aion-prove-all",
        help="Run all 8 AION Z3+SymPy proof suites (182 checks; 219 with --with-omega)",
    )
    p_prove_all.add_argument(
        "--with-omega",
        action="store_true",
        help="Also run the 37 Omega invention proofs (219/219 total)",
    )

    p_tokalcs = sub.add_parser(
        "tokalcs-demo",
        help="Run fast deterministic symplectic TokaLCS demonstration",
    )
    p_tokalcs.add_argument(
        "--n-per-regime", type=int, default=8, help="Scenarios per regime (default: 8)"
    )
    p_tokalcs.add_argument("--seed", type=int, default=20261222, help="Deterministic RNG seed")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "aion-shield":
        from discovery.aion import aion_shield

        return int(aion_shield.main(raw_argv[1:]))

    parser = _build_parser()
    args = parser.parse_args(raw_argv)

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

    if args.command == "aion-prove":
        from discovery.aion import run_aion_prove

        outcome = run_aion_prove()
        print(json.dumps(outcome, indent=2))
        totals = outcome["totals"]
        ok = outcome["all_passed"] and totals["total_checks"] == 121 and totals["total_passed"] == 121
        return 0 if ok else 1

    if args.command == "aion-demo":
        from discovery.aion import run_aion_demo

        outcome = run_aion_demo(
            n_trials=args.trials,
            n_generations=args.generations,
            compaction_p=args.compaction_p,
            lambda_ext=args.lambda_ext,
            seed=args.seed,
        )
        print(json.dumps(outcome, indent=2))
        arms = outcome["arms"]
        full = arms["full_aion"]
        ok = (
            full["survival_rate"] > arms["naive_llm"]["survival_rate"]
            and full["survival_rate"] > arms["no_autogenesis"]["survival_rate"]
            and full["mean_cum_bits_erased"] == 0.0
            and full["max_post_surgery_phi"] <= 1e-12
        )
        return 0 if ok else 1

    if args.command == "aion-prove-all":
        from discovery.aion import run_aion_prove_all

        outcome = run_aion_prove_all(with_omega=args.with_omega)
        print(json.dumps(outcome, indent=2))
        totals = outcome["totals"]
        expected = 219 if args.with_omega else 182
        ok = (
            outcome["all_passed"]
            and totals["aion_checks"] == 182
            and totals["aion_passed"] == 182
            and totals["total_checks"] == expected
            and totals["total_passed"] == expected
        )
        return 0 if ok else 1

    if args.command == "tokalcs-demo":
        from discovery.aion import run_tokalcs_demo

        outcome = run_tokalcs_demo(n_per_regime=args.n_per_regime, seed=args.seed)
        print(json.dumps(outcome, indent=2))
        ok = outcome["symplectic_preserved"] and outcome["max_numerical_symplectic_det_err"] < 1e-7
        return 0 if ok else 1

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
