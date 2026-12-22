"""OrthoCascade: Spectral Effective-Rank Discounted Verifier Cascade and Monoculture Breaker.

Cross-silo origin:
- Single-cell CRISPR perturbation geometric coherence (arXiv:2604.16642)
- Partially correlated verifier cascades (arXiv:2607.13918)
- Marchenko-Pastur random matrix bulk edge (math.PR)

Core mechanisms:
1. Roy-Vetterli spectral effective rank k_eff = exp(-sum(p_i * log(p_i))) over the
   eigenvalues of the verifier error-correlation matrix.
2. Marchenko-Pastur bulk upper edge lambda_+ = sigma^2 * (1 + sqrt(k/n))^2 with
   Tracy-Widom upper-tail guard so independent null controls do not suffer false
   over-discounting even at finite sample size n.
3. Proper asymmetric Bayesian likelihood-ratio fusion (clean pass rate vs defect
   miss rate) discounted dynamically by k_eff / k to prevent monoculture overconfidence.
4. OrthoCascade v1 (raw eRank discounting) vs OrthoCascade v2 (MP-thresholded
   spiked-eigenvalue excess discounting).
5. Greedy Marginal eRank-per-Dollar Orthogonal Verifier Selection.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
from scipy import stats


def marchenko_pastur_upper_edge(n_samples: int, k_verifiers: int, sigma2: float = 1.0) -> float:
    """Compute the Marchenko-Pastur upper bulk edge lambda_+ = sigma^2 * (1 + sqrt(k/n))^2."""
    if n_samples <= 0 or k_verifiers <= 0:
        raise ValueError("n_samples and k_verifiers must be positive")
    if sigma2 <= 0.0:
        raise ValueError("sigma2 must be positive")
    gamma = k_verifiers / float(n_samples)
    return float(sigma2 * (1.0 + math.sqrt(gamma)) ** 2)


def mp_finite_sample_margin(n_samples: int, k_verifiers: int, tw_sigma: float = 4.5) -> float:
    """Tracy-Widom upper-tail finite-sample margin above lambda_+."""
    gamma = k_verifiers / float(n_samples)
    tw_scale = (n_samples ** (-2.0 / 3.0)) * (
        (1.0 + math.sqrt(gamma)) * ((1.0 + math.sqrt(1.0 / gamma)) ** (1.0 / 3.0))
    )
    return float(tw_sigma * tw_scale)


def bbp_detectable_rho_floor(n_samples: int, k_verifiers: int, tw_sigma: float = 4.5) -> float:
    """Minimum equicorrelated pairwise rho guaranteed to exceed MP+TW threshold in expectation."""
    if k_verifiers <= 1:
        return 1.0
    thr = marchenko_pastur_upper_edge(max(2, n_samples - 1), k_verifiers) + mp_finite_sample_margin(
        max(2, n_samples - 1), k_verifiers, tw_sigma=tw_sigma
    )
    return float(min(1.0, max(0.0, (thr - 1.0) / float(k_verifiers - 1))))


def correlation_matrix_from_residuals(
    residuals: np.ndarray,
    sybil_jitter_tol: float = 1e-3,
) -> np.ndarray:
    """Compute a PSD sample error-correlation matrix from binary/real residuals (n x k).

    Hardened against OC-03 Sybil constant/jitter cloning: columns whose standard
    deviation collapses below `sybil_jitter_tol` (relative to scale max(1, |mean|))
    are treated as degenerate constant clones and receive +1.0 pairwise correlation
    with matching-mean clones instead of isotropic noise or identity padding.
    """
    arr = np.asarray(residuals, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("residuals must be a 2D array of shape (n_samples, k_verifiers)")
    n, k = arr.shape
    if k == 0 or n < 2:
        return np.eye(max(k, 1), dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        # Fail closed on NaN/Inf residuals: assume maximal correlation (monoculture).
        return np.ones((k, k), dtype=np.float64)

    means = arr.mean(axis=0)
    centered = arr - means[None, :]
    stds = centered.std(axis=0, ddof=1)
    # Collapse constant or micro-jitter Sybil clone columns (e.g. 1 + N(0, 1e-6))
    scales = np.maximum(1.0, np.abs(means))
    active = stds > (sybil_jitter_tol * scales)
    degenerate = ~active

    corr = np.eye(k, dtype=np.float64)
    if np.any(active):
        normed = centered[:, active] / stds[active]
        sub = (normed.T @ normed) / float(max(1, n - 1))
        sub = 0.5 * (sub + sub.T)
        np.fill_diagonal(sub, 1.0)
        corr[np.ix_(active, active)] = np.clip(sub, -1.0, 1.0)

    # Degenerate constant/near-constant NONZERO columns with agreeing mean sign
    # are perfectly redundant failure clones (Sybil clones -> correlation +1.0,
    # collapsing eRank toward 1.0!). All-zero columns (0 observed misses on rare
    # events, e.g. sparse Bernoulli p=0.02) are NOT merged (avoids OC-05 FP).
    deg_idx = np.where(degenerate)[0]
    for a_pos in range(len(deg_idx)):
        ia = int(deg_idx[a_pos])
        if abs(float(means[ia])) <= 1e-6:
            continue
        for b_pos in range(a_pos + 1, len(deg_idx)):
            ib = int(deg_idx[b_pos])
            if abs(float(means[ib])) <= 1e-6:
                continue
            diff = abs(float(means[ia] - means[ib]))
            ref = max(1.0, abs(float(means[ia])), abs(float(means[ib])))
            if diff <= 1e-2 * ref:
                corr[ia, ib] = 1.0
                corr[ib, ia] = 1.0
    # Guarantee PSD via eigenvalue floor
    eigvals, eigvecs = np.linalg.eigh(0.5 * (corr + corr.T))
    eigvals = np.clip(eigvals, 0.0, None)
    corr_psd = (eigvecs * eigvals) @ eigvecs.T
    np.fill_diagonal(corr_psd, 1.0)
    return corr_psd


def spectral_effective_rank(corr_or_residuals: np.ndarray, is_correlation: bool = False) -> float:
    """Compute Roy-Vetterli spectral effective rank exp(H(lambda / sum(lambda)))."""
    corr = np.asarray(corr_or_residuals, dtype=np.float64) if is_correlation else correlation_matrix_from_residuals(corr_or_residuals)
    if corr.shape[0] == 0:
        return 0.0
    if corr.shape[0] == 1:
        return 1.0
    eigvals = np.linalg.eigvalsh(0.5 * (corr + corr.T))
    eigvals = np.clip(eigvals, 0.0, None)
    total = float(eigvals.sum())
    if total <= 1e-15:
        return 1.0
    probs = eigvals / total
    probs = probs[probs > 1e-15]
    entropy = -float(np.sum(probs * np.log(probs)))
    erank = math.exp(entropy)
    return float(min(max(erank, 1.0), float(corr.shape[0])))


def analyze_spectrum(residuals: np.ndarray, tw_sigma: float = 4.5) -> dict[str, float | bool | str]:
    """Analyze verifier error spectrum against the Marchenko-Pastur bulk edge."""
    arr = np.asarray(residuals, dtype=np.float64)
    n, k = arr.shape
    corr = correlation_matrix_from_residuals(arr)
    eigvals = np.sort(np.clip(np.linalg.eigvalsh(0.5 * (corr + corr.T)), 0.0, None))[::-1]
    raw_erank = spectral_effective_rank(corr, is_correlation=True)
    lam_max = float(eigvals[0]) if len(eigvals) else 1.0
    lam_plus = marchenko_pastur_upper_edge(max(2, n - 1), k, sigma2=1.0)
    margin = mp_finite_sample_margin(max(2, n - 1), k, tw_sigma=tw_sigma)
    threshold = lam_plus + margin
    excess_ratio = lam_max / lam_plus if lam_plus > 0 else 1.0
    rho_floor = bbp_detectable_rho_floor(n, k, tw_sigma=tw_sigma)
    is_correlated = bool(lam_max > threshold)

    if not is_correlated:
        effective_k_mp = float(k)
    else:
        excess_eigs = eigvals[eigvals > threshold]
        spiked_sum = float(np.sum(excess_eigs))
        n_spikes = len(excess_eigs)
        rho_est = float(np.clip((lam_max - 1.0) / max(1.0, float(k) / n_spikes - 1.0), 0.0, 0.99))
        k_eff_intraclass = float(k) / (1.0 + max(0.0, float(k) / n_spikes - 1.0) * rho_est)
        effective_k_mp = float(min(max(min(raw_erank, k_eff_intraclass, float(n_spikes) + max(0.0, float(k) - spiked_sum)), 1.0), float(k)))

    return {
        "n_samples": float(n),
        "k_verifiers": float(k),
        "lambda_max": lam_max,
        "lambda_plus": lam_plus,
        "tw_threshold": threshold,
        "tw_sigma": float(tw_sigma),
        "bbp_detectable_rho_floor": rho_floor,
        "mp_excess_ratio": excess_ratio,
        "raw_erank": raw_erank,
        "mp_effective_k": effective_k_mp,
        "correlation_detected": is_correlated,
        "scope_note": "Static-calibration spectrum check; adaptive test-time collusion requires rolling online recalibration. Weak rho below bbp_detectable_rho_floor requires larger n_cal.",
    }


def select_orthogonal_verifiers(
    residuals: np.ndarray,
    costs: np.ndarray,
    budget: float,
    max_abs_corr: float = 0.85,
) -> tuple[list[int], float]:
    """Greedy marginal eRank-per-dollar orthogonal verifier selector with Sybil cap.

    Rejects any candidate whose pairwise |corr| with an already-selected verifier
    meets or exceeds `max_abs_corr` (prevents near-clone cost-gaming attacks).
    """
    arr = np.asarray(residuals, dtype=np.float64)
    c = np.asarray(costs, dtype=np.float64)
    _, k = arr.shape
    corr = correlation_matrix_from_residuals(arr)
    selected: list[int] = []
    spent = 0.0
    current_erank = 0.0
    remaining = set(range(k))
    while remaining:
        best_idx = -1
        best_gain_per_dollar = -1.0
        best_new_erank = current_erank
        for j in sorted(remaining):
            if spent + float(c[j]) > budget + 1e-12:
                continue
            if selected and any(abs(float(corr[j, s])) >= max_abs_corr for s in selected):
                continue
            cand = selected + [j]
            if len(cand) == 1:
                new_erank = 1.0
            else:
                sub = corr[np.ix_(cand, cand)]
                new_erank = spectral_effective_rank(sub, is_correlation=True)
            gain = max(0.0, new_erank - current_erank)
            if len(cand) > 1 and gain <= 1e-6:
                continue
            score = gain / max(1e-9, float(c[j]))
            if score > best_gain_per_dollar + 1e-12:
                best_gain_per_dollar = score
                best_idx = j
                best_new_erank = new_erank
        if best_idx < 0:
            break
        selected.append(best_idx)
        remaining.remove(best_idx)
        spent += float(c[best_idx])
        current_erank = best_new_erank
    return selected, float(spent)


def _logit(p: float) -> float:
    pc = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(pc / (1.0 - pc))


def _sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0 - 1e-15
    if x <= -35.0:
        return 1e-15
    return 1.0 / (1.0 + math.exp(-x))


def cascade_pass_probability(
    votes: np.ndarray,
    p_pass_given_clean: np.ndarray,
    p_pass_given_defect: np.ndarray,
    effective_k: float,
    prior_clean: float = 0.5,
) -> float:
    """Calibrated posterior P(clean | votes) using Bayes factors discounted by effective_k / k.

    votes: 1.0 = verifier says PASS, 0.0 = verifier FLAGS defect.
    """
    v = np.asarray(votes, dtype=np.float64)
    p_c = np.clip(np.asarray(p_pass_given_clean, dtype=np.float64), 0.01, 0.995)
    p_d = np.clip(np.asarray(p_pass_given_defect, dtype=np.float64), 0.005, 0.99)
    k = len(v)
    if k == 0:
        return prior_clean
    weight = min(1.0, max(1.0 / k, effective_k / float(k)))
    # Positive LLR favors clean; negative LLR favors defect.
    llr_pass = np.log(p_c / p_d)
    llr_flag = np.log((1.0 - p_c) / (1.0 - p_d))
    total_llr = float(np.sum(np.where(v >= 0.5, llr_pass, llr_flag)))
    return _sigmoid(_logit(prior_clean) + weight * total_llr)


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Compute binned Expected Calibration Error (lower is better)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if len(p) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if not np.any(mask):
            continue
        ece += (float(np.sum(mask)) / len(p)) * abs(float(np.mean(p[mask]) - np.mean(y[mask])))
    return float(ece)


def _simulate_regime(
    rng: np.random.Generator,
    k_total: int,
    rho: float,
    n_clusters: int,
    base_miss_prob: float,
    n_cal: int,
    n_test: int,
    cost_profile: np.ndarray,
    budget: float,
    independent_null: bool = False,
) -> dict[str, Any]:
    """Simulate correlated blind-spot calibration and test streams via latent Gaussian copula."""
    cluster_ids = np.array([i % max(1, n_clusters) for i in range(k_total)])
    z_miss = stats.norm.ppf(base_miss_prob)
    fp_prob = float(rng.uniform(0.05, 0.14))  # false alarm rate on clean items
    z_clean_pass = stats.norm.ppf(1.0 - fp_prob)

    def sample_defect_votes(n: int) -> np.ndarray:
        # 1 = verifier MISSED defect (wrongly voted PASS!), 0 = caught defect
        if independent_null or rho <= 0.0:
            raw = rng.standard_normal((n, k_total))
        else:
            raw = np.empty((n, k_total), dtype=np.float64)
            s_shared = math.sqrt(rho)
            s_ind = math.sqrt(1.0 - rho)
            for c in range(max(1, n_clusters)):
                cols = np.where(cluster_ids == c)[0]
                if len(cols) == 0:
                    continue
                shared = rng.standard_normal((n, 1))
                ind = rng.standard_normal((n, len(cols)))
                raw[:, cols] = s_shared * shared + s_ind * ind
        return (raw < z_miss).astype(np.float64)

    def sample_clean_votes(n: int) -> np.ndarray:
        # 1 = verifier correctly voted PASS on clean item, 0 = false alarm
        return (rng.standard_normal((n, k_total)) < z_clean_pass).astype(np.float64)

    # Strictly separate calibration set (no leakage to test set!)
    cal_def = sample_defect_votes(n_cal)
    cal_cln = sample_clean_votes(n_cal)
    # Laplace-smoothed empirical likelihoods
    p_pass_d = (cal_def.sum(axis=0) + 1.0) / (n_cal + 2.0)
    p_pass_c = (cal_cln.sum(axis=0) + 1.0) / (n_cal + 2.0)

    spec = analyze_spectrum(cal_def)
    raw_k = float(spec["raw_erank"])
    mp_k = float(spec["mp_effective_k"])
    detected = bool(spec["correlation_detected"])
    raw_over_disc = bool(raw_k < 0.85 * k_total)

    # Test set: 50% defects (label y=0), 50% clean (label y=1)
    n_def = n_test // 2
    n_cln = n_test - n_def
    def_votes = sample_defect_votes(n_def)  # FIXED SIGN: 1 = FALSE PASS on defect!
    cln_votes = sample_clean_votes(n_cln)   # 1 = TRUE PASS on clean!
    votes = np.vstack([def_votes, cln_votes])
    labels = np.concatenate([np.zeros(n_def), np.ones(n_cln)])

    # Budgeted subset selection
    sel_ortho, cost_ortho = select_orthogonal_verifiers(cal_def, cost_profile, budget)
    if not sel_ortho:
        sel_ortho = [int(np.argmin(cost_profile))]
        cost_ortho = float(cost_profile[sel_ortho[0]])
    perm = rng.permutation(k_total)
    sel_rand: list[int] = []
    cost_rand = 0.0
    for idx in perm:
        if cost_rand + float(cost_profile[idx]) <= budget + 1e-12:
            sel_rand.append(int(idx))
            cost_rand += float(cost_profile[idx])
    if not sel_rand:
        sel_rand = [int(perm[0])]
        cost_rand = float(cost_profile[sel_rand[0]])

    p_maj = votes.mean(axis=1)
    p_naive = np.array([
        cascade_pass_probability(votes[i], p_pass_c, p_pass_d, float(k_total))
        for i in range(n_test)
    ])
    p_v1 = np.array([
        cascade_pass_probability(votes[i], p_pass_c, p_pass_d, raw_k)
        for i in range(n_test)
    ])
    p_v2 = np.array([
        cascade_pass_probability(votes[i], p_pass_c, p_pass_d, mp_k)
        for i in range(n_test)
    ])

    sub_spec = analyze_spectrum(cal_def[:, sel_ortho]) if len(sel_ortho) > 1 else {"mp_effective_k": 1.0}
    p_ortho_sel = np.array([
        cascade_pass_probability(votes[i, sel_ortho], p_pass_c[sel_ortho], p_pass_d[sel_ortho], float(sub_spec["mp_effective_k"]))
        for i in range(n_test)
    ])
    p_rand_sel = np.array([
        cascade_pass_probability(votes[i, sel_rand], p_pass_c[sel_rand], p_pass_d[sel_rand], float(len(sel_rand)))
        for i in range(n_test)
    ])

    def summarize(probs: np.ndarray, run_cost: float, thr: float = 0.75) -> tuple[float, float, float]:
        accept = probs >= thr
        def_mask = labels == 0.0
        false_pass_rate = float(np.mean(accept[def_mask]))
        catches = float(np.sum(~accept[def_mask]))
        cost_per_catch = (run_cost * n_test) / max(1.0, catches)
        ece = expected_calibration_error(probs, labels)
        return false_pass_rate, ece, cost_per_catch

    full_cost = float(np.sum(cost_profile))
    return {
        "raw_over_discounted": raw_over_disc,
        "mp_over_discounted": detected,
        "majority": summarize(p_maj, full_cost, thr=0.50),
        "conf_weighted": summarize(p_naive, full_cost, thr=0.75),
        "ortho_v1_raw": summarize(p_v1, full_cost, thr=0.75),
        "ortho_v2_mp": summarize(p_v2, full_cost, thr=0.75),
        "ortho_sel": summarize(p_ortho_sel, cost_ortho, thr=0.75),
        "rand_sel": summarize(p_rand_sel, cost_rand, thr=0.75),
    }


def run_benchmark(n_correlated: int = 500, n_null: int = 100, seed: int = 42) -> dict[str, Any]:
    """Run adversarial correlated blind-spot benchmark + independent null controls."""
    rng = np.random.default_rng(seed)

    corr_rows: list[dict[str, Any]] = []
    for _ in range(n_correlated):
        k_total = int(rng.choice([6, 8, 10, 12]))
        rho = float(rng.uniform(0.55, 0.92))
        n_clusters = int(rng.choice([1, 2]))
        base_miss = float(rng.uniform(0.22, 0.45))
        n_cal = int(rng.choice([80, 120, 200]))
        costs = rng.uniform(0.6, 2.5, size=k_total)
        budget = float(np.sum(np.sort(costs)[: max(2, k_total // 2)]))
        corr_rows.append(
            _simulate_regime(rng, k_total, rho, n_clusters, base_miss, n_cal, 200, costs, budget, independent_null=False)
        )

    null_rows: list[dict[str, Any]] = []
    for _ in range(n_null):
        k_total = int(rng.choice([6, 8, 10, 12]))
        base_miss = float(rng.uniform(0.22, 0.45))
        # Include finite-sample regime n_cal=60..120 to honestly test raw eRank vs MP bulk edge!
        n_cal = int(rng.choice([60, 80, 120]))
        costs = rng.uniform(0.6, 2.5, size=k_total)
        budget = float(np.sum(np.sort(costs)[: max(2, k_total // 2)]))
        null_rows.append(
            _simulate_regime(rng, k_total, 0.0, k_total, base_miss, n_cal, 200, costs, budget, independent_null=True)
        )

    def agg(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
        arr = np.array([r[key] for r in rows], dtype=np.float64)
        return {
            "mean_false_pass_rate": round(float(arr[:, 0].mean()), 6),
            "mean_ece": round(float(arr[:, 1].mean()), 6),
            "mean_cost_per_catch": round(float(arr[:, 2].mean()), 4),
        }

    def p_val_less(rows: list[dict[str, Any]], a: str, b: str, col: int) -> float:
        xa = np.array([r[a][col] for r in rows], dtype=np.float64)
        xb = np.array([r[b][col] for r in rows], dtype=np.float64)
        if np.allclose(xa, xb):
            return 1.0
        _, p = stats.wilcoxon(xa, xb, alternative="less")
        return float(p)

    null_raw_fp = int(sum(1 for r in null_rows if r["raw_over_discounted"]))
    null_mp_fp = int(sum(1 for r in null_rows if r["mp_over_discounted"]))
    corr_mp_tp = int(sum(1 for r in corr_rows if r["mp_over_discounted"]))

    _, fisher_p = stats.fisher_exact(
        [[corr_mp_tp, n_correlated - corr_mp_tp], [null_mp_fp, n_null - null_mp_fp]],
        alternative="greater",
    )

    return {
        "seed": seed,
        "n_correlated_regimes": n_correlated,
        "n_null_independent_controls": n_null,
        "correlated_regimes": {
            "majority_vote": agg(corr_rows, "majority"),
            "confidence_weighted": agg(corr_rows, "conf_weighted"),
            "orthocascade_v1_raw_erank": agg(corr_rows, "ortho_v1_raw"),
            "orthocascade_v2_mp_erank": agg(corr_rows, "ortho_v2_mp"),
            "orthocascade_v2_budgeted_sel": agg(corr_rows, "ortho_sel"),
            "random_k_budgeted_sel": agg(corr_rows, "rand_sel"),
        },
        "null_independent_controls": {
            "v1_raw_false_over_discount_count": null_raw_fp,
            "v1_raw_false_over_discount_rate": round(null_raw_fp / n_null, 6),
            "v2_mp_false_over_discount_count": null_mp_fp,
            "v2_mp_false_over_discount_rate": round(null_mp_fp / n_null, 6),
            "correlated_detection_count": corr_mp_tp,
            "correlated_detection_rate": round(corr_mp_tp / n_correlated, 6),
            "fisher_detection_vs_null_p": float(fisher_p),
            "majority_vote": agg(null_rows, "majority"),
            "confidence_weighted": agg(null_rows, "conf_weighted"),
            "orthocascade_v2_mp_erank": agg(null_rows, "ortho_v2_mp"),
        },
        "paired_wilcoxon_p_values": {
            "v2_fp_less_than_majority": p_val_less(corr_rows, "ortho_v2_mp", "majority", 0),
            "v2_fp_less_than_conf_weighted": p_val_less(corr_rows, "ortho_v2_mp", "conf_weighted", 0),
            "v2_ece_less_than_majority": p_val_less(corr_rows, "ortho_v2_mp", "majority", 1),
            "v2_ece_less_than_conf_weighted": p_val_less(corr_rows, "ortho_v2_mp", "conf_weighted", 1),
            "v2_cpc_less_than_majority": p_val_less(corr_rows, "ortho_v2_mp", "majority", 2),
            "v2_cpc_less_than_conf_weighted": p_val_less(corr_rows, "ortho_v2_mp", "conf_weighted", 2),
            "ortho_sel_fp_less_than_random_k": p_val_less(corr_rows, "ortho_sel", "rand_sel", 0),
            "ortho_sel_cpc_less_than_random_k": p_val_less(corr_rows, "ortho_sel", "rand_sel", 2),
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
