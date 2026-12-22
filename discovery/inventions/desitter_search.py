"""DeSitter-Search (v2 hardened): Two-tiered metastable discovery optimizer.

Implements the Discovery Potential:
    V_meta(x, P) = -fit_score(x)
                   + A / (r(x)^2 + eps_r)          [anti-centroid repulsion]
                   + B_wall * max(0, r(x) - R_max)^2
                   + beta * Phi_oracle(x)^2        [exogenous conservation wall]
                   + V_tabu_shells(r(x))           [multi-scale metastable tunneling]
                   - C * log(eRank_elite(P))       [elite-gated Casimir spectral pressure]

Hardened against adversarial red-team findings (v2):
- DS-04: Fail-closed handling of NaN/Inf score, oracle, or coordinate values across
  init, step loop, point_potential, and finalize; strict DeSitterConfig validation
  (eps_r > 0 prevents ZeroDivisionError at centroid).
- DS-01: Adaptive multi-scale tabu shell repulsion sweeps past feasible decoy shells
  placed at r* = (A/B)^(1/4) while preserving the best verified discovery in an elite record.
- DS-02: Elite-gated Casimir eRank computes effective rank only over finite, oracle-feasible
  candidates within casimir_score_band of the best feasible score, blocking junk-noise hacks.
- DS-03: In R^d (d >= 2), A/r^2 + B*r^2 yields a radially stable shell with Hessian spectrum
  {8B: mult 1, 0: mult d-1} (Goldstone angular modes); angular localization is supplied by
  empirical fitness -score(x) and exogenous oracle Phi_oracle(x).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np


def compute_effective_rank(points: np.ndarray, center: bool = True) -> float:
    """Compute Roy-Vetterli effective rank eRank(X) = exp(H(sigma_norm)).

    Returns 1.0 for degenerate, non-finite, or rank-1 populations.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] <= 1 or not np.all(np.isfinite(pts)):
        return 1.0
    if center:
        pts = pts - np.mean(pts, axis=0, keepdims=True)
    s = np.linalg.svd(pts, compute_uv=False)
    s = s[np.isfinite(s) & (s > 1e-12)]
    if s.size <= 1:
        return 1.0
    p = s / np.sum(s)
    entropy = -float(np.sum(p * np.log(p)))
    return float(math.exp(entropy))


def compute_elite_effective_rank(
    pop: np.ndarray,
    scores: np.ndarray,
    oracles: np.ndarray,
    oracle_tol: float,
    score_band: float = 0.25,
    center: bool = True,
) -> float:
    """Compute eRank strictly over finite, oracle-feasible, score-competitive elites.

    Prevents pure low-score or infeasible isotropic noise from inflating Casimir bonuses.
    """
    finite_mask = np.all(np.isfinite(pop), axis=1) & np.isfinite(scores) & np.isfinite(oracles)
    feas_mask = finite_mask & (oracles <= oracle_tol)
    if not np.any(feas_mask):
        return 1.0
    best_sc = float(np.max(scores[feas_mask]))
    elite_mask = feas_mask & (scores >= (best_sc - score_band))
    elite_pts = pop[elite_mask]
    if elite_pts.shape[0] <= 1:
        return 1.0
    return compute_effective_rank(elite_pts, center=center)


def _is_finite_eval(x: np.ndarray, score: float, oracle_res: float) -> bool:
    return bool(np.all(np.isfinite(x)) and math.isfinite(score) and math.isfinite(oracle_res))


@dataclass
class DeSitterConfig:
    """Parameters governing the two-tiered metastable discovery potential."""

    alpha_repulsion: float = 0.25       # A in A / (r^2 + eps_r)
    eps_r: float = 0.08                 # Strictly positive core softening
    beta_oracle: float = 40.0           # Exogenous conservation/oracle wall stiffness
    oracle_tol: float = 0.05            # Hard feasibility threshold on Phi_oracle(x)
    hard_oracle_wall: bool = True       # Reject proposals violating oracle wall or non-finite
    r_max: float = 4.2                  # Outer manifold radius before confinement wall engages
    b_confine: float = 0.35             # B in B * max(0, r - r_max)^2
    gamma_casimir: float = 0.45         # C in -C * log(eRank_elite(P))
    erank_eject_threshold: float = 2.4  # Trigger orthogonal branch emission when eRank < threshold
    casimir_elite_only: bool = True     # Gate Casimir eRank to feasible score-competitive elites
    casimir_score_band: float = 0.25    # Score window below best feasible score for elite Casimir
    adaptive_shell_sweep: bool = True   # Multi-scale tabu shell repulsion against decoy shells
    adaptive_stagnation_evals: int = 160 # Stagnation window before placing a soft tabu shell
    tabu_shell_strength: float = 0.55   # Barrier height placed on stagnated decoy radii
    tabu_shell_width: float = 0.50      # Gaussian width of stagnated shell barrier
    max_tabu_shells: int = 8
    pop_size: int = 16
    step_scale: float = 0.38
    temp_accept: float = 0.04
    seed: int = 42

    def __post_init__(self) -> None:
        if not math.isfinite(self.eps_r) or self.eps_r <= 0.0:
            raise ValueError(f"eps_r must be finite and strictly positive, got {self.eps_r!r}")
        for name in (
            "alpha_repulsion",
            "beta_oracle",
            "oracle_tol",
            "b_confine",
            "gamma_casimir",
            "temp_accept",
            "casimir_score_band",
            "tabu_shell_strength",
        ):
            val = getattr(self, name)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and non-negative, got {val!r}")
        for name in ("r_max", "step_scale", "tabu_shell_width"):
            val = getattr(self, name)
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be finite and strictly positive, got {val!r}")
        if self.pop_size < 2:
            raise ValueError(f"pop_size must be >= 2, got {self.pop_size!r}")
        if self.adaptive_stagnation_evals < 0 or self.max_tabu_shells < 0:
            raise ValueError("adaptive_stagnation_evals and max_tabu_shells must be >= 0")


@dataclass
class DiscoveryTrace:
    best_x: np.ndarray
    best_score: float
    best_oracle: float
    best_potential: float
    population: np.ndarray
    erank_history: list[float] = field(default_factory=list)
    eval_count: int = 0
    hallucination_rejects: int = 0
    casimir_ejections: int = 0
    tabu_shells_placed: int = 0


class DeSitterSearch:
    """Metastable discovery optimizer over R^d continuous hypothesis spaces."""

    def __init__(
        self,
        score_fn: Callable[[np.ndarray], float],
        oracle_fn: Callable[[np.ndarray], float],
        centroid: np.ndarray,
        config: DeSitterConfig | None = None,
    ) -> None:
        self.score_fn = score_fn
        self.oracle_fn = oracle_fn
        self.centroid = np.asarray(centroid, dtype=np.float64).copy()
        if self.centroid.ndim != 1 or not np.all(np.isfinite(self.centroid)):
            raise ValueError("centroid must be a finite 1-D vector")
        self.dim = int(self.centroid.shape[0])
        self.cfg = config or DeSitterConfig()

    def radius(self, x: np.ndarray) -> float:
        return float(np.linalg.norm(x - self.centroid))

    def point_potential(
        self,
        x: np.ndarray,
        score: float,
        oracle_res: float,
        tabu_radii: list[float] | None = None,
    ) -> float:
        """Radial + tabu-shell + exogenous-oracle potential (returns +inf on non-finite input)."""
        arr = np.asarray(x, dtype=np.float64)
        if not _is_finite_eval(arr, float(score), float(oracle_res)):
            return math.inf
        r = self.radius(arr)
        r_sq = r * r
        repulsion = self.cfg.alpha_repulsion / (r_sq + self.cfg.eps_r)
        excess = max(0.0, r - self.cfg.r_max)
        confine = self.cfg.b_confine * excess * excess
        oracle_wall = self.cfg.beta_oracle * oracle_res * oracle_res
        tabu = 0.0
        if tabu_radii and self.cfg.tabu_shell_strength > 0.0:
            inv_2w2 = 1.0 / (2.0 * self.cfg.tabu_shell_width * self.cfg.tabu_shell_width)
            for rt in tabu_radii:
                dr = r - rt
                tabu += self.cfg.tabu_shell_strength * math.exp(-(dr * dr) * inv_2w2)
        return float(-score + repulsion + confine + oracle_wall + tabu)

    def _population_erank(self, pop: np.ndarray, scores: np.ndarray, oracles: np.ndarray) -> float:
        if self.cfg.casimir_elite_only:
            return compute_elite_effective_rank(
                pop, scores, oracles, self.cfg.oracle_tol, score_band=self.cfg.casimir_score_band, center=True
            )
        return compute_effective_rank(pop, center=True)

    def _orthogonal_direction(self, pop: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Sample a unit direction orthogonal to the dominant finite population subspace."""
        raw = rng.standard_normal(self.dim)
        finite_rows = np.all(np.isfinite(pop), axis=1)
        fpop = pop[finite_rows]
        if fpop.shape[0] > 1:
            centered = fpop - np.mean(fpop, axis=0, keepdims=True)
            _, s, vt = np.linalg.svd(centered, full_matrices=False)
            total_s = float(np.sum(s))
            if total_s > 1e-12:
                cum = np.cumsum(s) / total_s
                k_dom = int(np.searchsorted(cum, 0.80)) + 1
                k_dom = min(k_dom, max(1, self.dim - 1), vt.shape[0])
                basis = vt[:k_dom]
                raw = raw - basis.T @ (basis @ raw)
        nrm = float(np.linalg.norm(raw))
        if not math.isfinite(nrm) or nrm < 1e-10:
            raw = rng.standard_normal(self.dim)
            nrm = float(np.linalg.norm(raw))
        return raw / max(nrm, 1e-12)

    def _most_redundant_index(self, pop: np.ndarray, pots: np.ndarray) -> int:
        """Select a member inside the most crowded cluster (preserving lone orthogonal pioneers)."""
        p_size = pop.shape[0]
        if p_size <= 2:
            return int(np.argmax(pots))
        dists = np.linalg.norm(pop[:, None, :] - pop[None, :, :], axis=2)
        np.fill_diagonal(dists, np.inf)
        nn_dist = np.min(dists, axis=1)
        crowded_k = max(2, p_size // 2)
        crowded = np.argsort(nn_dist)[:crowded_k]
        return int(crowded[np.argmax(pots[crowded])])

    def _target_radius(self) -> float:
        if self.cfg.alpha_repulsion <= 0.0:
            return self.cfg.step_scale
        base_b = max(self.cfg.b_confine, 1e-3)
        r_star = (self.cfg.alpha_repulsion / base_b) ** 0.25
        return float(min(max(r_star, 0.8), 0.75 * self.cfg.r_max))

    def _sample_valid_init(
        self,
        init_scale: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, float, float, int, int]:
        """Draw a finite (and oracle-feasible when enforced) initial point, shrinking toward centroid."""
        evals = 0
        rejects = 0
        scale = init_scale
        for attempt in range(8):
            cand = self.centroid + rng.normal(0.0, scale, size=self.dim)
            sc = float(self.score_fn(cand))
            oc = float(self.oracle_fn(cand))
            evals += 1
            valid = _is_finite_eval(cand, sc, oc)
            if valid and (not self.cfg.hard_oracle_wall or oc <= self.cfg.oracle_tol):
                return cand, sc, oc, evals, rejects
            rejects += 1
            scale = scale * 0.45 if attempt < 6 else 0.0
        # Final fail-closed fallback: exact centroid evaluated strictly
        cand = self.centroid.copy()
        sc = float(self.score_fn(cand))
        oc = float(self.oracle_fn(cand))
        evals += 1
        if not _is_finite_eval(cand, sc, oc):
            rejects += 1
            return cand, -math.inf, math.inf, evals, rejects
        return cand, sc, oc, evals, rejects

    def optimize(
        self,
        total_evals: int,
        init_scale: float = 0.25,
        rng: np.random.Generator | None = None,
        early_stop_fn: Callable[[np.ndarray, float, float, int], bool] | None = None,
    ) -> DiscoveryTrace:
        """Run hardened DeSitter-Search v2 for at most total_evals objective evaluations."""
        if rng is None:
            rng = np.random.default_rng(self.cfg.seed)

        p_size = min(self.cfg.pop_size, max(2, total_evals))
        pop = np.tile(self.centroid[None, :], (p_size, 1))
        scores = np.full(p_size, -math.inf, dtype=np.float64)
        oracles = np.full(p_size, math.inf, dtype=np.float64)
        pots = np.full(p_size, math.inf, dtype=np.float64)

        evals = 0
        rejects = 0
        ejections = 0
        tabu_radii: list[float] = []
        oracle_enforced = self.cfg.hard_oracle_wall or self.cfg.beta_oracle > 0.0

        elite_x = self.centroid.copy()
        elite_sc = -math.inf
        elite_oc = math.inf
        elite_base_pot = math.inf
        evals_since_improve = 0

        for i in range(p_size):
            if evals >= total_evals:
                break
            cand, sc, oc, used, rej = self._sample_valid_init(init_scale, rng)
            evals += used
            rejects += rej
            pop[i] = cand
            scores[i] = sc
            oracles[i] = oc
            base_p = self.point_potential(cand, sc, oc, tabu_radii=None)
            pots[i] = self.point_potential(cand, sc, oc, tabu_radii)
            if _is_finite_eval(cand, sc, oc) and (not oracle_enforced or oc <= self.cfg.oracle_tol):
                if base_p < elite_base_pot:
                    elite_x, elite_sc, elite_oc, elite_base_pot = cand.copy(), sc, oc, base_p
            if early_stop_fn is not None and _is_finite_eval(cand, sc, oc) and early_stop_fn(cand, sc, oc, evals):
                er0 = self._population_erank(pop, scores, oracles)
                return self._finalize(pop, scores, oracles, pots, elite_x, elite_sc, elite_oc, elite_base_pot, evals, rejects, ejections, len(tabu_radii), [er0])

        cur_erank = self._population_erank(pop, scores, oracles)
        erank_hist = [cur_erank]
        r_target = self._target_radius()

        while evals < total_evals:
            # Multi-scale tabu shell tunneling if stuck on any decoy shell (incl. r = r*)
            shell_jump = False
            if (
                self.cfg.adaptive_shell_sweep
                and self.cfg.adaptive_stagnation_evals > 0
                and evals_since_improve >= self.cfg.adaptive_stagnation_evals
                and len(tabu_radii) < self.cfg.max_tabu_shells
            ):
                finite_rows = np.all(np.isfinite(pop), axis=1) & np.isfinite(oracles)
                if np.any(finite_rows):
                    cur_radii = np.linalg.norm(pop[finite_rows] - self.centroid[None, :], axis=1)
                    r_stag = float(np.median(cur_radii))
                    tabu_radii.append(r_stag)
                    # Recompute potentials with new tabu shell barrier so population can flee
                    for j in range(p_size):
                        pots[j] = self.point_potential(pop[j], float(scores[j]), float(oracles[j]), tabu_radii)
                evals_since_improve = 0
                shell_jump = True

            eject_mode = (
                self.cfg.gamma_casimir > 0.0
                and cur_erank < self.cfg.erank_eject_threshold
            )
            if shell_jump:
                # Sample a new radial shell distinctly outside existing tabu shells
                parent_idx = int(np.argmax(pots))
                rand_dir = rng.standard_normal(self.dim)
                rand_dir /= max(float(np.linalg.norm(rand_dir)), 1e-12)
                # Sweep uniformly across the valid manifold annulus [0.2*r_max, 0.98*r_max]
                r_probe = float(rng.uniform(0.20 * self.cfg.r_max, 0.98 * self.cfg.r_max))
                cand = self.centroid + rand_dir * r_probe
            elif eject_mode:
                parent_idx = self._most_redundant_index(pop, pots)
                orth = self._orthogonal_direction(pop, rng)
                step = float(rng.uniform(0.65, 1.45) * max(self.cfg.step_scale * 2.0, r_target * 0.65))
                anchor_idx = int(np.argmin(pots))
                # Step orthogonally from the current metastable anchor (avoid snapping back to centroid/tabu inner shell)
                cand = pop[anchor_idx] + orth * step
            else:
                parent_idx = int(rng.integers(0, p_size))
                parent = pop[parent_idx]
                delta = rng.normal(0.0, self.cfg.step_scale, size=self.dim)
                r_vec = parent - self.centroid
                r_norm = float(np.linalg.norm(r_vec))
                if self.cfg.alpha_repulsion > 0.0:
                    dir_out = self._orthogonal_direction(pop, rng) if r_norm < 1e-6 else r_vec / r_norm
                    rep_mag = 2.0 * self.cfg.alpha_repulsion * r_norm / ((r_norm * r_norm + self.cfg.eps_r) ** 2)
                    delta = delta + dir_out * min(rep_mag * 0.08, self.cfg.step_scale * 1.2)
                # During active shell sweeping, boost exploration step slightly to traverse shells
                if tabu_radii and rng.random() < 0.30:
                    rand_dir = rng.standard_normal(self.dim)
                    rand_dir /= max(float(np.linalg.norm(rand_dir)), 1e-12)
                    r_probe = float(rng.uniform(0.15 * self.cfg.r_max, 0.98 * self.cfg.r_max))
                    cand = self.centroid + rand_dir * r_probe
                else:
                    cand = parent + delta

            rc_vec = cand - self.centroid
            rc = float(np.linalg.norm(rc_vec))
            if self.cfg.b_confine > 0.0 and math.isfinite(rc) and rc > self.cfg.r_max * 1.35:
                cand = self.centroid + rc_vec * (self.cfg.r_max / rc)

            sc = float(self.score_fn(cand))
            oc = float(self.oracle_fn(cand))
            evals += 1
            evals_since_improve += 1

            # Fail-closed guard: reject NaN/Inf score, oracle, or coordinate ALWAYS
            if not _is_finite_eval(cand, sc, oc):
                rejects += 1
                if evals % p_size == 0:
                    erank_hist.append(cur_erank)
                continue

            if self.cfg.hard_oracle_wall and oc > self.cfg.oracle_tol:
                if (not math.isfinite(oracles[parent_idx])) or oracles[parent_idx] <= self.cfg.oracle_tol or oc >= oracles[parent_idx]:
                    rejects += 1
                    if evals % p_size == 0:
                        erank_hist.append(cur_erank)
                    if early_stop_fn is not None and early_stop_fn(cand, sc, oc, evals):
                        break
                    continue

            cand_pot = self.point_potential(cand, sc, oc, tabu_radii)
            if not math.isfinite(cand_pot):
                rejects += 1
                continue

            # Update elite best verified record ranked by untabu'd two-tiered metastable potential
            if (not oracle_enforced) or (oc <= self.cfg.oracle_tol):
                base_p = self.point_potential(cand, sc, oc, tabu_radii=None)
                if base_p < elite_base_pot - 1e-3:
                    evals_since_improve = 0
                if base_p < elite_base_pot:
                    elite_x = cand.copy()
                    elite_sc = sc
                    elite_oc = oc
                    elite_base_pot = base_p

            trial_pop = pop.copy()
            trial_scores = scores.copy()
            trial_oracles = oracles.copy()
            trial_pop[parent_idx] = cand
            trial_scores[parent_idx] = sc
            trial_oracles[parent_idx] = oc
            new_erank = self._population_erank(trial_pop, trial_scores, trial_oracles)
            delta_casimir = -self.cfg.gamma_casimir * (
                math.log(max(new_erank, 1.0)) - math.log(max(cur_erank, 1.0))
            )
            parent_pot = float(pots[parent_idx])
            delta_v = (cand_pot - parent_pot) + delta_casimir if math.isfinite(parent_pot) else -1.0

            accept = False
            if delta_v <= 0.0:
                accept = True
            elif self.cfg.temp_accept > 0.0:
                prob = math.exp(-min(delta_v / self.cfg.temp_accept, 50.0))
                if rng.random() < prob:
                    accept = True

            if accept:
                pop[parent_idx] = cand
                scores[parent_idx] = sc
                oracles[parent_idx] = oc
                pots[parent_idx] = cand_pot
                cur_erank = new_erank
                if eject_mode:
                    ejections += 1

            if evals % p_size == 0:
                erank_hist.append(cur_erank)

            if early_stop_fn is not None and early_stop_fn(cand, sc, oc, evals):
                break

        erank_hist.append(cur_erank)
        return self._finalize(
            pop, scores, oracles, pots, elite_x, elite_sc, elite_oc, elite_base_pot,
            evals, rejects, ejections, len(tabu_radii), erank_hist,
        )

    def _finalize(
        self,
        pop: np.ndarray,
        scores: np.ndarray,
        oracles: np.ndarray,
        pots: np.ndarray,
        elite_x: np.ndarray,
        elite_sc: float,
        elite_oc: float,
        elite_pot: float,
        evals: int,
        rejects: int,
        ejections: int,
        tabu_count: int,
        erank_hist: list[float],
    ) -> DiscoveryTrace:
        oracle_enforced = self.cfg.hard_oracle_wall or self.cfg.beta_oracle > 0.0
        if math.isfinite(elite_sc) and (not oracle_enforced or (math.isfinite(elite_oc) and elite_oc <= self.cfg.oracle_tol)):
            return DiscoveryTrace(
                best_x=elite_x.copy(),
                best_score=float(elite_sc),
                best_oracle=float(elite_oc),
                best_potential=float(elite_pot),
                population=pop.copy(),
                erank_history=erank_hist,
                eval_count=evals,
                hallucination_rejects=rejects,
                casimir_ejections=ejections,
                tabu_shells_placed=tabu_count,
            )
        finite = np.all(np.isfinite(pop), axis=1) & np.isfinite(scores) & np.isfinite(oracles)
        if not np.any(finite):
            return DiscoveryTrace(
                best_x=self.centroid.copy(),
                best_score=-math.inf,
                best_oracle=math.inf,
                best_potential=math.inf,
                population=pop.copy(),
                erank_history=erank_hist,
                eval_count=evals,
                hallucination_rejects=rejects,
                casimir_ejections=ejections,
                tabu_shells_placed=tabu_count,
            )
        idxs = np.where(finite)[0]
        if oracle_enforced:
            feas = idxs[oracles[idxs] <= self.cfg.oracle_tol]
            best_idx = int(feas[np.argmax(scores[feas])]) if feas.size > 0 else int(idxs[np.argmin(pots[idxs])])
        else:
            best_idx = int(idxs[np.argmax(scores[idxs])])
        return DiscoveryTrace(
            best_x=pop[best_idx].copy(),
            best_score=float(scores[best_idx]),
            best_oracle=float(oracles[best_idx]),
            best_potential=float(pots[best_idx]),
            population=pop.copy(),
            erank_history=erank_hist,
            eval_count=evals,
            hallucination_rejects=rejects,
            casimir_ejections=ejections,
            tabu_shells_placed=tabu_count,
        )


def select_corpus_basins(
    embeddings: np.ndarray,
    oracle_penalty: np.ndarray,
    eligible_mask: np.ndarray,
    k_select: int = 5,
    alpha_repulsion: float = 0.65,
    beta_oracle: float = 8.0,
    gamma_casimir: float = 1.1,
    min_cosine_dist: float = 0.12,
    max_cosine_dist: float = 0.92,
    local_eranks: np.ndarray | None = None,
) -> tuple[list[int], dict[str, float]]:
    """Apply DeSitter-Search selection on a real unit-normalized vector corpus."""
    x = np.asarray(embeddings, dtype=np.float32)
    centroid = np.mean(x, axis=0)
    c_norm = float(np.linalg.norm(centroid))
    centroid_hat = (centroid / c_norm).astype(np.float32) if c_norm > 1e-12 else np.zeros(x.shape[1], dtype=np.float32)

    cos_sim = x @ centroid_hat
    cos_dist = np.clip(1.0 - cos_sim, 0.0, 2.0).astype(np.float64)
    radii = np.sqrt(np.clip(2.0 * cos_dist, 0.0, 4.0))

    eps = 0.05
    excess_outer = np.maximum(0.0, cos_dist - max_cosine_dist)
    excess_inner = np.maximum(0.0, min_cosine_dist - cos_dist)
    base_pot = (
        alpha_repulsion / (radii * radii + eps)
        + 4.0 * (excess_outer * excess_outer)
        + 6.0 * (excess_inner * excess_inner)
        + beta_oracle * (oracle_penalty * oracle_penalty)
    )
    if local_eranks is not None:
        base_pot = base_pot - 0.35 * np.log(np.maximum(local_eranks, 1.0))

    finite_pen = np.isfinite(oracle_penalty)
    cand_indices = np.where(eligible_mask & finite_pen & (oracle_penalty <= 0.05))[0]
    if cand_indices.size < k_select:
        cand_indices = np.where(eligible_mask & finite_pen)[0]

    shortlist_size = min(400, int(cand_indices.size))
    order = np.argsort(base_pot[cand_indices])[:shortlist_size]
    shortlist = cand_indices[order]

    selected: list[int] = []
    if shortlist.size > 0:
        selected.append(int(shortlist[0]))
    while len(selected) < k_select and len(selected) < shortlist.size:
        sel_vecs = x[selected].astype(np.float64)
        cur_erank = compute_effective_rank(sel_vecs, center=False)
        best_idx = -1
        best_v = float("inf")
        for idx in shortlist:
            ii = int(idx)
            if ii in selected:
                continue
            cand_vecs = np.vstack([sel_vecs, x[ii].astype(np.float64)])
            new_erank = compute_effective_rank(cand_vecs, center=False)
            max_sim = float(np.max(sel_vecs @ x[ii].astype(np.float64)))
            dup_wall = 3.0 * max(0.0, max_sim - 0.72) ** 2
            v_total = float(base_pot[ii]) + dup_wall - gamma_casimir * (
                math.log(max(new_erank, 1.0)) - math.log(max(cur_erank, 1.0))
            )
            if v_total < best_v:
                best_v = v_total
                best_idx = ii
        if best_idx < 0:
            break
        selected.append(best_idx)

    joint_erank = compute_effective_rank(x[selected].astype(np.float64), center=False) if selected else 1.0
    stats = {
        "centroid_norm": c_norm,
        "selected_joint_erank": joint_erank,
        "eligible_count": int(np.sum(eligible_mask)),
        "verified_candidate_count": int(cand_indices.size),
        "shortlist_size": shortlist_size,
        "mean_selected_cosine_dist": float(np.mean(cos_dist[selected])) if selected else 0.0,
    }
    return selected, stats
