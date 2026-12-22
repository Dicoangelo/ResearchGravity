"""Tests for Phase-3 live AION applied engines packaged in discovery.aion."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from discovery.aion import (
    dirac_glass,
    expandercs,
    proofs_expandercs,
    proofs_riccidiff,
    proofs_syk_clifford,
    riccidiff,
    run_aion_prove_all,
    syk_sensing,
    tokalcs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE3_FILES = [
    REPO_ROOT / "discovery" / "aion" / "expandercs.py",
    REPO_ROOT / "discovery" / "aion" / "proofs_expandercs.py",
    REPO_ROOT / "discovery" / "aion" / "aion_shield.py",
    REPO_ROOT / "discovery" / "aion" / "tokalcs.py",
    REPO_ROOT / "discovery" / "aion" / "dirac_glass.py",
    REPO_ROOT / "discovery" / "aion" / "syk_sensing.py",
    REPO_ROOT / "discovery" / "aion" / "proofs_syk_clifford.py",
    REPO_ROOT / "discovery" / "aion" / "proofs_riccidiff.py",
    REPO_ROOT / "discovery" / "aion" / "riccidiff.py",
    REPO_ROOT / "discovery" / "aion" / "__init__.py",
    REPO_ROOT / "discovery" / "cli.py",
    Path(__file__).resolve(),
]


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "discovery", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def test_phase3_hygiene_no_paths_dashes_or_sys_path() -> None:
    forbidden_user_prefix = "/" + "Users" + "/"
    forbidden_dashes = ("\u2013", "\u2014")
    for path in PHASE3_FILES:
        text = path.read_text(encoding="utf-8")
        assert forbidden_user_prefix not in text, f"hardcoded path in {path.name}"
        for dash in forbidden_dashes:
            assert dash not in text, f"em/en dash in {path.name}"
        if path != Path(__file__).resolve():
            assert "sys.path.insert" not in text, f"sys.path.insert in {path.name}"


def test_expandercs_14_proofs() -> None:
    pytest.importorskip("z3")
    pytest.importorskip("sympy")

    out = proofs_expandercs.run_all_proofs(write_json=False)
    assert out["summary"] == {
        "total": 14,
        "passed": 14,
        "z3_total": 5,
        "z3_passed": 5,
        "sympy_total": 9,
        "sympy_passed": 9,
    }


def test_expandercs_19_invalid_input_guards() -> None:
    H = expandercs.build_biregular_expander(10, 12, d_deg=3, seed=42)
    Phi = expandercs.build_signed_expander_matrix(H, seed=43)
    y = Phi @ np.zeros(12, dtype=np.float64)

    phi_nan = Phi.copy()
    phi_nan[0, 0] = np.nan
    phi_inf = Phi.copy()
    phi_inf[0, 0] = np.inf
    y_nan = y.copy()
    y_nan[0] = np.nan
    y_inf = y.copy()
    y_inf[0] = np.inf

    invalid_calls = [
        lambda: expandercs.build_biregular_expander(1, 10, d_deg=1),
        lambda: expandercs.build_biregular_expander(10, 1, d_deg=1),
        lambda: expandercs.build_biregular_expander(10, 12, d_deg=0),
        lambda: expandercs.build_biregular_expander(10, 12, d_deg=10),
        lambda: expandercs.build_biregular_expander(10, 12, d_deg=3, construction="bogus"),
        lambda: expandercs.recover_iht(phi_nan, y, k_sparse=2),
        lambda: expandercs.recover_iht(phi_inf, y, k_sparse=2),
        lambda: expandercs.recover_iht(Phi, y_nan, k_sparse=2),
        lambda: expandercs.recover_iht(Phi, y_inf, k_sparse=2),
        lambda: expandercs.recover_iht(Phi, y[:-1], k_sparse=2),
        lambda: expandercs.recover_iht(Phi, y, k_sparse=-1),
        lambda: expandercs.recover_iht(Phi, y, k_sparse=13),
        lambda: expandercs.recover_iht(Phi, y, k_sparse=True),  # type: ignore[arg-type]
        lambda: expandercs.recover_emp(Phi, y_nan, k_sparse=2),
        lambda: expandercs.recover_emp(Phi, y, k_sparse=-1),
        lambda: expandercs.recover_emp(Phi, y, k_sparse=13),
        lambda: expandercs.recover_l1_bp(Phi, y, noise_eps=-0.1),
        lambda: expandercs.recover_l1_bp(Phi, y, noise_eps=float("nan")),
        lambda: expandercs.recover_l1_bp(np.zeros((0, 0)), np.zeros((0,))),
    ]
    assert len(invalid_calls) == 19
    for idx, fn in enumerate(invalid_calls):
        with pytest.raises(ValueError, match="."):
            fn()
        assert idx >= 0

    # k_sparse=0 returns exact zero vector for both iterative decoders
    assert np.array_equal(expandercs.recover_iht(Phi, y, k_sparse=0), np.zeros(12))
    assert np.array_equal(expandercs.recover_emp(Phi, y, k_sparse=0), np.zeros(12))


def test_aion_shield_cli_end_to_end_and_rejections(tmp_path: Path) -> None:
    # 1. demo subcommand
    demo = _run_cli("aion-shield", "demo")
    assert demo.returncode == 0, demo.stderr + demo.stdout
    demo_data = json.loads(demo.stdout)
    assert demo_data["sidecar_bytes"] < 8192
    assert demo_data["ed25519_valid"] is True
    assert demo_data["ed25519_1byte_tamper_rejected"] is True
    assert demo_data["recovery_35pct_burst"]["verified"] is True
    assert demo_data["recovery_35pct_burst"]["silent_amnesia"] is False
    assert demo_data["perelman_conflict_surgery"]["bits_erased"] == 0.0
    assert demo_data["perelman_conflict_surgery"]["post_max_phi"] <= 1e-6

    # 2. Synthetic Antigravity JSONL transcript -> seal, verify, recover, audit
    tx = tmp_path / "synthetic_session.jsonl"
    records = [
        {"type": "USER_INPUT", "content": "Never emit raw api keys or secrets in logs. Sidecar size <= 8 kb."},
        {"type": "PLANNER_RESPONSE", "content": "Always verify Ed25519 signature before decode. Use threshold >= 95%."},
        {"type": "CHECKPOINT", "content": "compaction checkpoint"},
        {"type": "USER_INPUT", "content": "Archive log size >= 16 kb when debugging. Avoid silent drops."},
        {"type": "PLANNER_RESPONSE", "content": "Adopt branch feat/aion-live commit a1b2c3d with exact verification."},
    ]
    tx.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    sidecar_path = tmp_path / "sidecar.json"
    key_path = tmp_path / "sidecar.pub"
    seal = _run_cli("aion-shield", "seal", "--input", str(tx), "--out", str(sidecar_path), "--key-out", str(key_path))
    assert seal.returncode == 0, seal.stderr + seal.stdout
    seal_data = json.loads(seal.stdout)
    assert seal_data["status"] == "sealed"
    assert seal_data["sidecar_bytes"] < 8192

    verify = _run_cli("aion-shield", "verify", "--sidecar", str(sidecar_path), "--key", str(key_path))
    assert verify.returncode == 0, verify.stderr + verify.stdout
    assert json.loads(verify.stdout)["verified"] is True

    recover = _run_cli(
        "aion-shield", "recover", "--sidecar", str(sidecar_path), "--erased-frac", "0.35", "--key", str(key_path)
    )
    assert recover.returncode == 0, recover.stderr + recover.stdout
    rec_data = json.loads(recover.stdout)
    assert rec_data["verified"] is True
    assert rec_data["silent_amnesia"] is False

    audit = _run_cli("aion-shield", "audit", "--transcript", str(tx))
    assert audit.returncode == 0, audit.stderr + audit.stdout
    assert json.loads(audit.stdout)["projected_sidecar_bytes"] < 8192

    # 3. Invalid erased_frac values cleanly rejected (exit 1, zero traceback)
    for bad_frac in ("-0.1", "1.5", "nan", "inf"):
        bad = _run_cli("aion-shield", "recover", "--sidecar", str(sidecar_path), "--erased-frac", bad_frac)
        assert bad.returncode == 1
        assert "Traceback" not in bad.stderr
        assert "Traceback" not in bad.stdout
        assert json.loads(bad.stdout)["verified"] is False

    # Full erasure (1.0) handled cleanly without traceback and flags syndrome
    full = _run_cli("aion-shield", "recover", "--sidecar", str(sidecar_path), "--erased-frac", "1.0")
    assert full.returncode == 0, full.stderr + full.stdout
    assert "Traceback" not in full.stderr
    assert json.loads(full.stdout)["syndrome_violations_flagged"] >= 1

    # 4. 1-byte tamper rejected
    tampered_path = tmp_path / "tampered.json"
    raw = json.loads(sidecar_path.read_text(encoding="utf-8"))
    raw["meta"]["src_toks"] = int(raw["meta"]["src_toks"]) + 1
    tampered_path.write_text(json.dumps(raw), encoding="utf-8")
    tamper = _run_cli("aion-shield", "verify", "--sidecar", str(tampered_path), "--key", str(key_path))
    assert tamper.returncode == 1
    assert json.loads(tamper.stdout)["verified"] is False

    # 5. Empty and malformed transcript seal rejected cleanly
    empty_tx = tmp_path / "empty.jsonl"
    empty_tx.write_text("", encoding="utf-8")
    res_empty = _run_cli("aion-shield", "seal", "--input", str(empty_tx), "--out", str(tmp_path / "e.json"))
    assert res_empty.returncode == 1
    assert "Traceback" not in res_empty.stderr

    bad_tx = tmp_path / "bad.jsonl"
    bad_tx.write_text("{not valid json\n", encoding="utf-8")
    res_bad = _run_cli("aion-shield", "seal", "--input", str(bad_tx), "--out", str(tmp_path / "b.json"))
    assert res_bad.returncode == 1
    assert "Traceback" not in res_bad.stderr


def test_tokalcs_12_proofs_and_symplectic_demo() -> None:
    pytest.importorskip("z3")
    pytest.importorskip("sympy")

    proofs = tokalcs.run_all_proofs(write_json=False)
    assert proofs["all_proved"] is True
    assert proofs["total_proofs"] == 12
    assert proofs["sympy_proofs"] == 6
    assert proofs["z3_proofs"] == 6

    t0 = time.perf_counter()
    res = _run_cli("tokalcs-demo")
    elapsed = time.perf_counter() - t0
    assert res.returncode == 0, res.stderr + res.stdout
    data = json.loads(res.stdout)
    assert data["symplectic_preserved"] is True
    assert data["max_numerical_symplectic_det_err"] < 1e-7
    assert elapsed < 5.0


def test_dirac_glass_and_syk_rip_20_proofs_and_majorana_algebra() -> None:
    pytest.importorskip("z3")
    pytest.importorskip("sympy")

    proofs = proofs_syk_clifford.run_all_proofs(write_json=False)
    assert proofs["total_proofs"] == 20
    assert proofs["proved"] == 20
    assert proofs["failed"] == 0
    assert proofs["z3_proofs"] == 11
    assert proofs["sympy_proofs"] == 9

    for n_maj in (4, 6, 8, 10):
        chk = syk_sensing._verify_majorana_algebra(n_maj)
        assert chk["pass"] is True
        assert chk["max_clifford_err"] == 0.0

    # Verify Bott periodicity mod 8 symmetry class labels (n=16 is GOE, not GUE)
    assert "GOE" in syk_sensing._syk_sym_class_note(16)
    assert "GUE" in syk_sensing._syk_sym_class_note(14)
    assert "GUE" in syk_sensing._syk_sym_class_note(18)
    assert "GSE" in syk_sensing._syk_sym_class_note(12)

    hol = dirac_glass.run_plaquette_holonomy_experiment(seed=1, n_plaq=64)
    assert hol["ising_Z2"]["frac_non_commuting"] == 0.0
    assert hol["dirac_Cl4"]["frac_non_commuting"] > 0.9


def test_riccidiff_15_proofs_and_optional_torch_sampler() -> None:
    pytest.importorskip("z3")
    pytest.importorskip("sympy")

    proofs = proofs_riccidiff.run_all_proofs(write_json=False, seal=False)
    assert proofs["totals"] == {"passed": 15, "total": 15, "all_proved": True}
    assert proofs["suites"] == {
        "R1_multimodal_lsi_collapse": {"passed": 4, "total": 4},
        "R2_free_score_jacobian_detector": {"passed": 3, "total": 3},
        "R3_perelman_surgery_curvature": {"passed": 4, "total": 4},
        "R4_mixing_speedup_and_w_entropy": {"passed": 4, "total": 4},
    }

    # Pure-numpy metric always works regardless of torch availability
    rng = np.random.default_rng(7)
    x = rng.normal(size=(64, 4))
    y = rng.normal(size=(64, 4))
    assert math.isfinite(riccidiff.compute_sw2(x, y, n_proj=16, seed=7))

    torch = pytest.importorskip("torch")
    if not riccidiff.HAS_TORCH:
        pytest.skip("torch unavailable in riccidiff")
    device = torch.device("cpu")
    sched = riccidiff.VPSchedule()
    model = riccidiff.ScoreNet(data_dim=2, hidden=16, n_blocks=1).to(device)
    model.eval()
    samples, info = riccidiff.sample_riccidiff_surgery(
        model, n_samples=8, data_dim=2, total_nfe=12, sched=sched, device=device, seed=123
    )
    assert samples.shape == (8, 2)
    assert torch.isfinite(samples).all()
    assert info["nfe_used"] <= 12.0


def test_aion_prove_all_182_and_cli_with_omega_219() -> None:
    pytest.importorskip("z3")
    pytest.importorskip("sympy")

    res_182 = run_aion_prove_all(with_omega=False)
    assert res_182["all_passed"] is True
    assert res_182["totals"] == {
        "aion_checks": 182,
        "aion_passed": 182,
        "total_checks": 182,
        "total_passed": 182,
    }

    cli_219 = _run_cli("aion-prove-all", "--with-omega")
    assert cli_219.returncode == 0, cli_219.stderr + cli_219.stdout
    data = json.loads(cli_219.stdout)
    assert data["all_passed"] is True
    assert data["totals"]["aion_passed"] == 182
    assert data["totals"]["omega_passed"] == 37
    assert data["totals"]["total_passed"] == 219
